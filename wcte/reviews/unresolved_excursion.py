"""Test an apparently sharp double turn against one angularly connected path."""

import numpy as np

from elastic_changes import ElasticPath
from intervening_hadron_tracks import AperturePath
from material import material
from simultaneous_turns import point
from wcte.counting import track_counting


class HydrogenPath(ElasticPath):
    def __init__(self, model, coordinates):
        super().__init__(model, coordinates, material('proton')['mass'])


def grouped_chart(base):
    class AngularlyConnectedPath(base):
        def full(self, coordinates):
            x, jacobian, slack, gradient = super().full(coordinates)
            axes = np.stack([x[i:i+3] for i in (3,12,21)])
            derivative = np.stack([jacobian[i:i+3] for i in (3,12,21)])
            cosine = np.einsum('ij,ij->i', axes[:-1], axes[1:])
            slope = (np.einsum('ip,ipd->id', axes[:-1], derivative[1:]) +
                     np.einsum('ip,ipd->id', axes[1:], derivative[:-1]))
            minimum = track_counting.get().merge_cosine + 5.e-5
            return x, jacobian, np.r_[slack,cosine-minimum], np.vstack([gradient,slope])

    return AngularlyConnectedPath


def transfer(choice, sharp, grouped, scale):
    from causal_track_geometry import refit
    from receiver_geometry_holdout import ReceiverLikelihood, receiver_folds
    from repeatable_turns import visibility_without_outer_tracks

    likelihood = ReceiverLikelihood(choice)
    folds = receiver_folds(choice.model.active, choice.model.pos)
    weight = np.array([2., 2. * choice.time_weight])
    material_models = (('oxygen',ElasticPath),('hydrogen',HydrogenPath),('inelastic',AperturePath))
    alternatives = [(mode,chart,grouped_chart(chart)) for mode,chart in material_models]
    scores, support = [], []
    original = choice.receiver_weights
    try:
        for fold in np.unique(folds):
            held = folds == fold
            choice.receiver_weights = (~held).astype(float)
            readings, current = [], []
            for mode, chart, connected in alternatives:
                free = refit(choice, sharp, mode, emission_times=True, material_chart=chart, iterations=32)
                joined = refit(choice, grouped, mode, emission_times=True, material_chart=connected, iterations=32)
                if free is None or joined is None or joined['count'] != 1:
                    return None
                independent = visibility_without_outer_tracks(choice, free)[0] if free['count'] == 3 else 0.
                current.append(independent)
                readings.append([likelihood(row)[held].sum(0) @ weight for row in (free, joined)])
            support.append(current)
            scores.append(readings)
    finally:
        choice.receiver_weights = original
    forecasts = np.asarray(scores)
    free, connected = forecasts.sum(0).T
    difference = connected.max() - free.max()
    fold_difference = forecasts[:,:,1].max(1)-forecasts[:,:,0].max(1)
    if (difference <= scale or np.count_nonzero(fold_difference>0.) < 2
            or np.count_nonzero(connected-free>scale) < 2 or np.max(support) >= .05):
        return None
    return dict(predictive_gain=float(difference), material_gain=(connected-free).tolist(),
                best_fit_by_fold=fold_difference.tolist(), maximum_fold_visibility=np.max(support,axis=1).tolist())


def compare(choice, rows, particle):
    from repeatable_turns import visibility_without_outer_tracks
    from rounded_elastic_turns import PMT_FACE_RADIUS_MM, ambiguous_turns, pool_return

    if particle not in ('pion','proton') or not rows:
        return rows
    event = choice.event
    sharp = max(rows,key=lambda row:point(row,event))
    history = sharp.get('_transport')
    if (sharp['count'] != 3 or sharp['label'] != 'matched_elastic_excursion' or history is None
            or history[0] != (particle,)*3 or len(sharp['_template'].amplitudes) >= 63
            or sharp.get('_kept') != ((1,),(3,),(5,)) or sharp.get('resolved_ring_credit')
            or sharp.get('visible_charge_credit')):
        return rows
    sections = np.asarray(history[1][3:-2]).reshape(3,9)
    if (sections[0,:3] @ sections[2,:3] < track_counting.get().merge_cosine
            or sections[1,6]*sections[1,7] > .001*PMT_FACE_RADIUS_MM
            or not ambiguous_turns(choice, sharp)):
        return rows
    probability, support = visibility_without_outer_tracks(choice, sharp)
    if probability >= .05:
        return rows
    nominal = point(sharp,event)
    scale = np.log(max(2,len(choice.q)))
    cap = np.minimum(choice.q,2.)
    rings = sharp['fractions']['prompt'][:,1:]
    pooled = rings.sum(1)
    mass = cap @ rings
    if min(mass[[0,2]]) < 2.*choice.minimum:
        return rows
    competitors = []
    for row in rows:
        if row['count'] != 1 or row.get('_transport',[()])[0] != history[0] or point(row,event) < nominal-3.*scale:
            continue
        contour = row['fractions']['prompt'][:,1]
        agreement = 2.*(cap @ np.minimum(contour,pooled))/(cap @ (contour+pooled))
        retention = (cap @ np.minimum(contour[:,None],rings))/mass
        if agreement >= .97 and min(retention) >= .95:
            competitors.append((row,agreement,retention))
    if not competitors:
        return rows
    single, agreement, retention = max(competitors,key=lambda candidate:point(candidate[0],event))
    evidence = transfer(choice,sharp,single,scale)
    if evidence is None:
        return rows
    output = pool_return(choice,sharp)
    output['short_return_evidence'] = dict(**evidence, independent_pmts=support, threshold_probability=probability,
                                           pooled_light_dice=float(agreement), retained=retention.tolist())
    return [output if row is sharp else row for row in rows]
