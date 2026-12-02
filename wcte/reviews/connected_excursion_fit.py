"""Refit a weakly supported excursion as one physically connected contour."""

from dataclasses import replace

import numpy as np

from simultaneous_turns import point
from unresolved_excursion import AperturePath, ElasticPath, HydrogenPath
from wcte.counting import track_counting


MATERIAL_MODELS = (('inelastic',AperturePath),('oxygen',ElasticPath),('hydrogen',HydrogenPath))


def shared_cone_chart(base):
    first, second = np.triu_indices(3,1)

    class SharedConePath(base):
        def full(self, coordinates):
            values, jacobian, slack, gradient = super().full(coordinates)
            axes = np.stack([values[i:i+3] for i in (3,12,21)])
            slopes = np.stack([jacobian[i:i+3] for i in (3,12,21)])
            cosine = np.einsum('ij,ij->i',axes[first],axes[second])
            slope = (np.einsum('ij,ijk->ik',axes[first],slopes[second])+
                     np.einsum('ij,ijk->ik',axes[second],slopes[first]))
            limit = track_counting.get().merge_cosine + 5.e-5
            return values,jacobian,np.r_[slack,cosine-limit],np.vstack([gradient,slope])

    return SharedConePath


def candidate_models(choice, sharp, soft):
    from beam_window_light import crosses_hardware
    from causal_track_geometry import refit
    from linked_pion_tracks import archived_paths
    from receiver_dispersion import rescore
    from simultaneous_turns import fit_joint
    from track_coordinates import coarse_search

    parts, start = sharp['_transport']
    earlier, later = start[3:6], start[21:24]
    for mode, base in MATERIAL_MODELS:
        chart = shared_cone_chart(base)
        options = dict(inelastic_chart=chart) if mode=='inelastic' else dict(elastic_chart=chart)
        for fraction in (.2,.5,.8):
            coordinates = start.copy()
            direction = (1.-fraction)*earlier + fraction*later
            coordinates[12:15] = direction/np.linalg.norm(direction)
            # These close angular hypotheses use the same surveyed receivers in
            # the optimizer and in the final detector comparison.
            cached = coarse_search.set(None)
            try:
                draft = fit_joint(choice,parts,coordinates,soft,'inelastic' if mode=='inelastic' else True,**options)
            finally:
                coarse_search.reset(cached)
            if draft is None or draft['count'] != 1:
                continue
            refined = refit(choice,draft,mode,emission_times=True,material_chart=chart,iterations=38)
            for candidate in (draft,refined):
                if (candidate is not None and candidate['count'] == 1
                        and not any(crosses_hardware(p) for _,p in archived_paths(candidate))):
                    final, = rescore(choice,[candidate])
                    yield mode,chart,final


def prediction_transfer(choice, sharp, grouped, mode, chart, scale):
    from causal_track_geometry import refit
    from receiver_geometry_holdout import ReceiverLikelihood, receiver_folds

    assignment = receiver_folds(choice.model.active,choice.model.pos)
    likelihood = ReceiverLikelihood(choice)
    weights = np.array([2.,2.*choice.time_weight])
    fixed = [replace(r['_template'],amplitudes=r['_rates'].sum(0)) for r in (sharp,grouped)]
    original = choice.receiver_weights
    fixed_gains, moved_gains, counts = [], [], []
    try:
        for fold in np.unique(assignment):
            held = assignment==fold
            choice.receiver_weights = (~held).astype(float)
            a,b = [choice.fit(t,initial_clocks=r['clocks'],iterations=28) for t,r in zip(fixed,(sharp,grouped),strict=True)]
            proposed = refit(choice,grouped,mode,emission_times=True,material_chart=chart,iterations=30)
            rivals = [refit(choice,sharp,name,emission_times=True,material_chart=model,iterations=30)
                      for name,model in MATERIAL_MODELS]
            if any(row is None for row in [a,b,proposed,*rivals]):
                return None
            full = likelihood(proposed)[held].sum(0) @ weights
            moved_gains.append([float(full-likelihood(row)[held].sum(0)@weights) for row in rivals])
            fixed_gains.append(float((likelihood(b)[held]-likelihood(a)[held]).sum(0)@weights))
            counts.append(proposed['count'])
    finally:
        choice.receiver_weights = original
    if sum(fixed_gains) <= 3.*scale or counts.count(1) < 2:
        return None
    moving = np.asarray(moved_gains)
    if min(moving.sum(axis=0)) <= 2.*scale:
        return None
    if min(fixed_gains) <= 0.:
        # Refit geometry in the training modules when a fixed three-section
        # template extrapolates unevenly across the detector.
        conservative = moving.min(axis=1)
        if (np.count_nonzero(np.asarray(fixed_gains) > 0.) < 2
                or conservative.sum() - conservative.max(initial=0.) <= 0.):
            return None
    return dict(fixed_forecast=fixed_gains, refitted_forecast=moved_gains, refitted_count=counts)


def compare(choice, rows, particle):
    from calibrated_receiver_review import module_likelihood_difference, photocathode_forecast
    from charge_time_merge import independently_illuminated
    from repeatable_turns import visibility_without_outer_tracks
    from rounded_elastic_turns import PMT_FACE_RADIUS_MM
    from simultaneous_turns import nuisance

    if particle not in ('pion','proton') or not rows:
        return []
    event = choice.event
    sharp = max(rows,key=lambda row:point(row,event))
    transport = sharp.get('_transport')
    if (sharp['count'] != 3 or sharp['label'] != 'matched_elastic_excursion' or transport is None
            or transport[0] != (particle,)*3 or sharp.get('_kept') != ((1,),(3,),(5,))
            or sharp.get('visible_charge_credit') or sharp.get('resolved_ring_credit')):
        return []
    segments = np.asarray(transport[1][3:-2]).reshape(3,9)
    lengths = segments[:,6]*segments[:,7]
    if (segments[0,:3] @ segments[2,:3] < track_counting.get().merge_cosine
            or lengths[1] > .5*min(lengths[0],lengths[2])):
        return []
    probability, source_support = visibility_without_outer_tracks(choice,sharp)
    # A short middle section can appear distinct in the fitted assignment
    # while still lying inside one resolvable contour. Extend the geometric
    # comparison to that case only when the middle fits within a PMT radius.
    possible_independent_middle = probability >= .05
    if probability >= .95 or (possible_independent_middle and lengths[1] > .001 * PMT_FACE_RADIUS_MM):
        return []
    soft = nuisance(sharp)
    if soft is None:
        return []
    rings = sharp['fractions']['prompt'][:,1:]
    cap = np.minimum(choice.q,2.)
    mass = cap @ rings
    if min(mass[[0,2]]) < 2.*choice.minimum:
        return []
    if possible_independent_middle and any(independently_illuminated(sharp, pair, event, cap)
                                           for pair in ((0, 1), (1, 2), (0, 2))):
        return []
    best = max(candidate_models(choice,sharp,soft),key=lambda entry:point(entry[2],event),default=None)
    if best is None:
        return []
    mode,chart,row = best
    gain = point(row,event)-point(sharp,event)
    scale = np.log(max(2,len(choice.q)))
    charge, conditional_time, raw = module_likelihood_difference(choice, sharp, row)
    timing_budget = min(2. * scale, .5 * charge.sum())
    if (gain <= 3.*scale or charge.sum() <= 0. or 2. * choice.time_weight * conditional_time.sum() < -timing_budget
            or raw.sum()-raw.max(initial=0.) <= 2.*scale):
        return []
    previous, new = rings.sum(1), row['fractions']['prompt'][:,1]
    pooled = 2.*(cap @ np.minimum(previous,new))/(cap @ (previous+new))
    retained = (cap @ np.minimum(rings,new[:,None]))/mass
    lost_middle = mass[1] * (1. - retained[1])
    if pooled < .95 or min(retained[[0, 2]]) < .95 or (retained[1] < .95 and lost_middle >= choice.minimum):
        return []
    check = photocathode_forecast(choice, sharp, row, gain)
    if min(check) <= 2.*scale:
        return []
    held = prediction_transfer(choice,sharp,row,mode,chart,scale)
    if held is None:
        return []
    return [dict(row,label='connected_excursion_'+row['label'],short_return_evidence=dict(
        **held, score_gain=float(gain), pooled_light_dice=float(pooled), retained=retained.tolist(),
        independent_middle_pmts=source_support, interleaved_forecast=check.tolist()))]
