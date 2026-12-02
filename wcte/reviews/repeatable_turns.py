"""Require independently predicted light from a fitted short excursion."""

from dataclasses import replace

import numpy as np

from simultaneous_turns import point


def visibility_without_outer_tracks(choice, row):
    from photon_partition import photon_numbers
    from visible_probability import visibility

    before, middle, after = row['fractions']['prompt'][:, 1:].T
    independent = np.maximum(0., middle - np.maximum(before, after))
    photons = photon_numbers(choice.q)
    presence = -np.expm1(photons * np.log1p(-np.clip(independent, 0., 1. - 1.e-14)))
    return visibility(choice.event.pmt_ids, presence)


def transfer(choice, sharp, single):
    from causal_track_geometry import refit
    from intervening_hadron_tracks import AperturePath
    from receiver_geometry_holdout import ReceiverLikelihood, receiver_folds

    template = replace(single['_template'], amplitudes=single['_rates'].sum(0))
    likelihood = ReceiverLikelihood(choice)
    folds = receiver_folds(choice.model.active, choice.model.pos)
    weight = np.array([2., 2. * choice.time_weight])
    comparison = (('oxygen', None), ('hydrogen', None), ('inelastic', AperturePath))
    original = choice.receiver_weights
    scores, confidence = [], []
    try:
        for fold in np.unique(folds):
            held = folds == fold
            choice.receiver_weights = (~held).astype(float)
            fixed = choice.fit(template, initial_clocks=single['clocks'], iterations=26)
            moving = refit(choice, single, 'inelastic', emission_times=True, material_chart=AperturePath, iterations=28)
            if fixed is None or moving is None or moving['count'] != 1:
                return None
            reference = [likelihood(row)[held].sum(0) @ weight for row in (fixed, moving)]
            forecast, visible = [], []
            for material, chart in comparison:
                alternate = refit(choice, sharp, material, emission_times=True, material_chart=chart, iterations=28)
                if alternate is None:
                    return None
                result = likelihood(alternate)[held].sum(0) @ weight
                forecast.append(result - np.asarray(reference))
                visible.append(visibility_without_outer_tracks(choice, alternate)[0] if alternate['count'] == 3 else 0.)
            scores.append(forecast)
            confidence.append(visible)
    finally:
        choice.receiver_weights = original
    evidence = np.asarray(scores).sum(0)
    visibility_by_fold = np.asarray(confidence).max(1)
    if np.max(evidence) >= -np.log(2.) or np.count_nonzero(visibility_by_fold < .5) < 2:
        return None
    return dict(receiver_evidence=evidence.tolist(), maximum_fold_visibility=visibility_by_fold.tolist())


def compare(choice, rows, particle):
    from entrance_track import Aperture
    from rounded_elastic_turns import PMT_FACE_RADIUS_MM, pool_return, short_return

    if particle not in ('pion', 'proton') or not rows:
        return rows
    event = choice.event
    leader = max(rows, key=lambda row: point(row, event))
    if (leader['count'] != 3 or leader['label'] != 'matched_elastic_excursion' or not short_return(leader)
            or leader.get('visible_charge_credit') or leader.get('resolved_ring_credit')):
        return rows
    species, coordinates = leader['_transport']
    middle_length = coordinates[18] * coordinates[19]
    if species[0] != particle or middle_length > .001 * PMT_FACE_RADIUS_MM or len(leader['_template'].amplitudes) >= 63:
        return rows
    probability, support = visibility_without_outer_tracks(choice, leader)
    if probability >= .95:
        return rows
    reference = point(leader, event)
    scale = np.log(max(2, len(choice.q)))
    port = Aperture()
    cap = np.minimum(choice.q, 2.)
    old = leader['fractions']['prompt'][:, 1:]
    total = old.sum(1)
    strength = cap @ old
    if min(strength[[0, 2]]) < 2. * choice.minimum:
        return rows
    alternatives = []
    for row in rows:
        if row['count'] != 1 or point(row, event) < reference - scale or row.get('electron_turn_posterior'):
            continue
        transport = row.get('_transport')
        if (transport is None or transport[0] != (particle,) or abs(transport[1][2] - port.z) > .012
                or transport[1][5] < .92):
            continue
        new = row['fractions']['prompt'][:, 1]
        pooled = 2. * (cap @ np.minimum(new, total)) / (cap @ (new + total))
        retained = (cap @ np.minimum(new[:, None], old)) / strength
        if pooled >= .93 and min(retained[[0, 2]]) >= .93:
            alternatives.append((row, pooled, retained))
    if not alternatives:
        return rows
    other, pooled, retained = max(alternatives, key=lambda entry: point(entry[0], event))
    evidence = transfer(choice, leader, other)
    if evidence is None:
        return rows
    output = pool_return(choice, leader)
    output['short_return_evidence'] = dict(**evidence, independent_pmts=support, threshold_probability=probability,
                                           one_ring_score_gap=float(point(other, event) - reference),
                                           pooled_light_dice=float(pooled), retained=retained.tolist())
    return [output if row is leader else row for row in rows]


def confirm_missing_middle(choice, rows, particle):
    """Compare two aligned outer sections when their short middle was uncounted."""
    from charge_time_merge import independently_illuminated
    from entrance_track import Aperture
    from shared_residual_ring import combine
    from wcte.counting import track_counting

    if particle not in ('pion','proton') or not rows:
        return rows
    event = choice.event
    leader = max(rows,key=lambda row:point(row,event))
    history = leader.get('_transport')
    if (leader['count'] != 2 or history is None or history[0] != (particle,)*3
            or leader.get('_kept') != ((1,),(5,)) or '_template' not in leader
            or len(leader['_template'].amplitudes) >= 63 or leader.get('visible_charge_credit')
            or leader.get('resolved_ring_credit')):
        return rows
    sections = np.asarray(history[1][3:-2]).reshape(3,9)
    lengths = sections[:,6]*sections[:,7]
    if (lengths[1] > min(.020,.35*lengths[0],.35*lengths[2])
            or sections[0,:3] @ sections[2,:3] < track_counting.get().merge_cosine):
        return rows
    aperture = Aperture()
    if abs(history[1][2]-aperture.z) > .012 or history[1][5] < .92:
        return rows
    cap = np.minimum(choice.q,2.)
    if independently_illuminated(leader,(0,1),event,cap):
        return rows
    early = leader['fractions']['prompt'][:,1:]
    total = early.sum(1)
    strength = cap @ early
    reference = point(leader,event)
    scale = np.log(max(2,len(choice.q)))
    if min(strength) < choice.minimum:
        return rows
    alternatives = []
    for row in rows:
        rival = row.get('_transport')
        if (row['count'] != 1 or rival is None or rival[0] not in ((particle,), (particle,)*2)
                or abs(rival[1][2]-aperture.z) > .012 or rival[1][5] < .92
                or point(row,event) < reference-scale or row.get('electron_turn_posterior')):
            continue
        contour = row['fractions']['prompt'][:,1]
        pooled = 2.*(cap @ np.minimum(contour,total))/(cap @ (contour+total))
        retained = (cap @ np.minimum(contour[:,None],early))/strength
        if pooled >= .97 and min(retained) >= .95:
            alternatives.append((row,pooled,retained))
    if not alternatives:
        return rows
    rival, pooled, retained = max(alternatives,key=lambda item:point(item[0],event))
    evidence = transfer(choice,leader,rival)
    if evidence is None:
        return rows
    corrected = combine(choice,leader,list(leader['_kept']),0,1,'one_beam_')
    corrected['short_return_evidence'] = dict(**evidence, pooled_light_dice=float(pooled), retained=retained.tolist(),
                                             one_ring_score_gap=float(point(rival,event)-reference))
    return [corrected if row is leader else row for row in rows]
