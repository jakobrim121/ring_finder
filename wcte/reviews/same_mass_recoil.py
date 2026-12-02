"""Fit a measured short charged recoil with the incoming particle's mass."""

from dataclasses import replace

import numpy as np

from simultaneous_turns import point


def starts(row, incoming):
    from linked_pion_tracks import archived_paths
    from material import material
    from simultaneous_turns import nuisance
    from wcte.counting import track_counting

    previous = archived_paths(row)
    others = nuisance(row)
    if len(previous)<2 or others is None or others[6] or previous[0][0]!=incoming:
        return
    first = previous[0][1]
    table = material(incoming)
    settings = row["_transport"][1][-2:]
    limit = track_counting.get().merge_cosine
    for j, (kind, segment) in enumerate(previous[1:],1):
        traveled = segment[9]*segment[10]
        if kind==incoming or traveled<.03 or first[3:6]@segment[3:6] >= limit:
            continue
        different = material(kind)
        measured = float(different["energy_at"](1000.*segment[9]))*table["mass"]/different["mass"]
        route = first.copy()
        route[10] += sum(p[9]*p[10] for _,p in previous[1:j])/route[9]
        available = float(table["energy_at"](1000.*route[9]*(1.-route[10])))
        if route[10]>=.99 or available<=table["energy"][0]+13.:
            continue
        for scale, length_ratio in ((.9,.9),(1.,1.45),(1.15,1.9)):
            energy = np.clip(scale*measured,table["energy"][0]+10.,available-3.)
            ran = .001*float(table["range_at"](energy))
            length = min(.98*ran,length_ratio*traveled)
            if length>=.025:
                path = segment.copy()
                path[9:11] = ran,length/ran
                yield np.r_[route,path[3:],settings],others


def candidates(choice, old, incoming):
    from beam_window_light import crosses_hardware
    from causal_track_geometry import refit
    from indirect_light import extend
    from intervening_hadron_tracks import AperturePath
    from linked_pion_tracks import archived_paths
    from receiver_dispersion import rescore
    from simultaneous_turns import fit_joint
    from track_coordinates import coarse_search
    from unresolved_excursion import ElasticPath, HydrogenPath

    for x, light in starts(old,incoming):
        for mode, chart in (("inelastic",AperturePath),("oxygen",ElasticPath),("hydrogen",HydrogenPath)):
            options = dict(inelastic_chart=chart) if mode=="inelastic" else dict(elastic_chart=chart)
            token = coarse_search.set(None)
            try:
                initial = fit_joint(choice,(incoming,incoming),x,light,
                                    "inelastic" if mode=="inelastic" else True,**options)
            finally:
                coarse_search.reset(token)
            if initial is None or initial["count"]!=2:
                continue
            timed = refit(choice,initial,mode,emission_times=True,material_chart=chart,iterations=33)
            for state in (initial,timed):
                if (state is None or state["count"]!=2
                        or any(crosses_hardware(p) for _,p in archived_paths(state))):
                    continue
                reflected = extend(choice,state)
                for fit in rescore(choice,[r for r in (state,reflected) if r is not None and r["count"]==2]):
                    yield state,fit,mode,chart


def forecasts(choice, old, draft, candidate, method, law, scale):
    from calibrated_receiver_review import interleaving,profile
    from causal_track_geometry import refit
    from indirect_light import extend
    from intervening_hadron_tracks import AperturePath
    from linked_pion_tracks import archived_paths
    from receiver_geometry_holdout import ReceiverLikelihood,receiver_folds
    from within_module_pattern import measure

    weights = np.array([2.,2.*choice.time_weight])
    likelihood = ReceiverLikelihood(choice)
    ids = choice.model.active
    folds = receiver_folds(ids,choice.model.pos)
    layouts = (interleaving(choice.model),(ids//100+ids%100)%2)
    score = (likelihood(candidate)-likelihood(old)).sum(0)@weights
    interleaved = score+profile(choice,candidate,layouts)-profile(choice,old,layouts)
    if min(interleaved)<=scale:
        return None
    a,b = measure(choice,old),measure(choice,candidate)
    if a is None or b is None:
        return None
    q,j = np.subtract(b,a)
    module = 2.*(q+choice.time_weight*(j-q))
    without_largest = module.sum()-module.max(initial=0.)
    if without_largest<=0.:
        return None
    templates = [replace(row["_template"],amplitudes=row["_rates"].sum(0)) for row in (old,candidate)]
    daughter = archived_paths(draft)[1][1]
    fixed,refitted = [],[]
    saved = choice.receiver_weights
    try:
        for i in np.unique(folds):
            held = folds==i
            choice.receiver_weights = (~held).astype(float)
            fixed_models = [choice.fit(t,iterations=28,initial_clocks=r["clocks"])
                            for t,r in zip(templates,(old,candidate),strict=True)]
            baseline = refit(choice,old,"inelastic",material_chart=AperturePath,emission_times=True,iterations=33)
            moving = refit(choice,draft,method,material_chart=law,emission_times=True,iterations=33)
            if baseline is None or moving is None or moving["count"]!=2 or any(r is None for r in fixed_models):
                return None
            predicted = archived_paths(moving)[1][1]
            if np.linalg.norm(predicted[:3]-daughter[:3])>.14 or predicted[3:6]@daughter[3:6]<.97:
                return None
            if "_wall_return_start" in candidate:
                moving = extend(choice,moving)
                if moving is None or moving["count"]!=2:
                    return None
            before,after = fixed_models
            still = (likelihood(after)[held]-likelihood(before)[held]).sum(0)@weights
            geom = (likelihood(moving)[held]-likelihood(baseline)[held]).sum(0)@weights
            if still<-.5*scale or geom<=.5*scale:
                return None
            fixed.append(float(still))
            refitted.append(float(geom))
    finally:
        choice.receiver_weights = saved
    if sum(fixed)<=2.*scale or sum(refitted)<=4.*scale:
        return None
    return dict(fixed_geometry_forecast=fixed,refitted_geometry_forecast=refitted,
                interleaved_forecast=interleaved.tolist(),within_module_outside_largest=float(without_largest))


def compare(choice, rows, incoming):
    from visible_charge_comparison import added_ring

    if incoming not in ("pion","proton") or not rows:
        return []
    event = choice.event
    old = max(rows,key=lambda row:point(row,event))
    chain = old.get("_transport")
    if (old["count"]!=1 or chain is None or len(set(chain[0]))<2 or chain[0][0]!=incoming
            or old.get("_kept")!=((1,),) or old.get("resolved_ring_credit")
            or old.get("visible_charge_credit") or old.get("electron_turn_posterior")):
        return []
    scale = np.log(max(2,len(choice.q)))
    original = old["fractions"]["prompt"]
    options = []
    for draft,fit,mode,law in candidates(choice,old,incoming):
        gain = point(fit,event)-point(old,event)
        if gain<=2.*scale:
            continue
        q = fit["charge_by_module"]-old["charge_by_module"]
        t = fit["joint_by_module"]-old["joint_by_module"]-q
        pulse = 2.*(q+choice.time_weight*t)
        if q.sum()<=0. or t.sum()<=0. or pulse.sum()-pulse.max(initial=0.)<=0.:
            continue
        extra = added_ring(original,fit["fractions"]["prompt"],choice.q,event.pmt_ids//100)
        if (extra is None or extra["weakest_retention"]<.95 or extra["fresh_capped_pe"]<2.*choice.minimum
                or extra["fresh_dominant_pmts"]<choice.minimum or extra["effective_modules"]<4.):
            continue
        options.append((gain,draft,fit,mode,law,extra))
    if not options:
        return []
    gain,draft,fit,mode,law,extra = max(options,key=lambda row:row[0])
    evidence = forecasts(choice,old,draft,fit,mode,law,scale)
    if evidence is None:
        return []
    return [dict(fit,label="same_mass_recoil_"+fit["label"],
                 same_mass_recoil=dict(**evidence,likelihood_gain=float(gain),**extra))]
