"""Replace a bright disputed cone with a separate finite pion interpretation."""

from dataclasses import replace

import numpy as np

from simultaneous_turns import point


def pion_state(path, species, shift, scale):
    from material import material

    pion, original = material("pion"), material(species)
    length = path[9]*path[10]
    energy = original["energy_at"](1000.*path[9]) * pion["mass"]/original["mass"]
    minimum, maximum = .001*pion["margin_mm"], .001*pion["maximum_range_mm"]
    if species == "electron" and energy > pion["energy"][-1]:
        # Its direction still nominates a path when its velocity cannot
        # constrain the pion's range.
        ran = length + minimum
    else:
        ran = .001*pion["range_at"](np.clip(energy,pion["energy"][0],pion["energy"][-1]))
    candidate = np.asarray(path).copy()
    candidate[:3] += shift*candidate[3:6]
    candidate[6:9] = 0.
    ran = np.clip(ran,1.10*minimum,.998*maximum)
    candidate[9] = min(.998*maximum,scale*ran)
    candidate[10] = np.clip(length/ran,.015,.99)
    return candidate


def reduced_scene(choice, donor, column):
    from replace_prompt_pulse import direct_paths
    from ridge_cascade import omit

    paths = direct_paths(donor)
    if column not in paths or column+1 in paths:
        return None
    omitted = (column,column+1)
    remaining = np.setdiff1d(np.arange(donor["_rates"].shape[1]),omitted)
    # Preserve the original complexity charge. No reduction for the
    # removed column is needed to establish support for the new fit.
    base = omit(donor,omitted,0)
    row = choice.fit(base["_template"],initial_clocks=base["clocks"],iterations=25)
    if row is None:
        return None
    row["_kept"] = base["_kept"]
    row["_ridge_paths"] = {i:(kind,path,8) for i,c in enumerate(remaining)
                          if c in paths for kind,path in (paths[c],)}
    row["_electron_paths"] = base["_electron_paths"]
    row["scattering_cost"] = base["scattering_cost"]
    return row


def starting_paths(choice, records, donor, column):
    from beam_window_light import crosses_hardware
    from physical_pulse import wavefront
    from replace_prompt_pulse import direct_paths
    from value_only_receiver import receiver_values

    model = choice.model
    idx = model.ix
    cap = np.minimum(choice.q,2.)
    if choice.receiver_weights is not None:
        cap *= choice.receiver_weights[idx]
    base = donor["_rates"]
    footprint = base[idx,column]/np.maximum(1.e-20,base[idx].sum(axis=1))
    strength = cap@footprint
    template = donor["_template"]
    phase = template.center[:,column-1]+donor["clocks"][template.time_groups[column-1]]
    positions = []
    for row in records:
        direct = {**row.get("_wall_direct_geometry",{}),**direct_paths(row)}
        for c,(species,path) in direct.items():
            if (row is donor and c != column) or path[9]*path[10] < .04:
                continue
            rate = row["_rates"][idx]
            common = cap @ np.minimum(footprint,rate[:,c]/np.maximum(1.e-20,rate.sum(axis=1)))
            if common < .18*strength:
                continue
            if any(np.linalg.norm(path[:3]-p[:3])<.042 and path[3:6]@p[3:6]>.996 for p in positions):
                continue
            positions.append(path)
            for shift, scale in ((0.,1.),(.10,1.25),(-.10,1.5),(.18,1.6)):
                seed = pion_state(path,species,shift,scale)
                if crosses_hardware(seed):
                    continue
                light = receiver_values(model.pos,model.normals,seed,5,"pion").sum(0)
                w = cap*footprint*light[idx]
                if w.sum() <= 1.e-15:
                    continue
                front = wavefront(model.pos,model.normals,seed,"pion",order=8)[0][0]
                clock = np.average(phase[idx]-front[idx],weights=w)
                yield common,seed,(0.,{},light/light.sum(),base[:,column:column+2].sum(),front),clock
            if len(positions)>=4:
                return


def fit_replacement(choice, records, donor, column):
    from beam_window_light import crosses_hardware
    from finite_daughter import geometry_fit
    from indirect_light import extend
    from residual_charged_track import trial_seed

    old = reduced_scene(choice,donor,column)
    if old is None:
        return
    starts = sorted(starting_paths(choice,records,donor,column),key=lambda row:-row[0])
    for _, start, mode, clock in starts[:10]:
        seed = trial_seed(choice,old,mode,initial_clock=clock)
        if seed is None:
            continue
        draft, new_column, _ = seed
        draft["_ridge_paths"] = old["_ridge_paths"]
        draft["_electron_paths"] = old["_electron_paths"]
        fitted = geometry_fit(choice,draft,new_column,"pion",start,False,keep_clocks=True)
        if (fitted is None or fitted["count"]!=donor["count"]
                or crosses_hardware(fitted["daughter_path"])):
            continue
        for row in (fitted,extend(choice,fitted)):
            if row is not None and row["count"]==donor["count"]:
                yield row,fitted["daughter_path"]


def forecasts(choice, records, old, donor, column, path, scale):
    from causal_track_geometry import refit
    from intervening_hadron_tracks import AperturePath
    from receiver_geometry_holdout import ReceiverLikelihood, receiver_folds

    like = ReceiverLikelihood(choice)
    folds = receiver_folds(choice.model.active,choice.model.pos)
    weights = np.array([2.,2.*choice.time_weight])
    basis = replace(old["_template"],amplitudes=old["_rates"].sum(0))
    observed, displaced = [], []
    saved = choice.receiver_weights
    try:
        for f in np.unique(folds):
            withheld = folds==f
            training = ~withheld
            choice.receiver_weights = training.astype(float)
            ranked = ((like(row),p) for row,p in fit_replacement(choice,records,donor,column))
            winner = max(ranked,key=lambda row:like_sum(row[0],training,weights),default=None)
            fixed = choice.fit(basis,initial_clocks=old["clocks"],iterations=30)
            if fixed is None or winner is None:
                return None
            value,predicted = winner
            if np.linalg.norm(predicted[:3]-path[:3])>.16 or predicted[3:6]@path[3:6]<.97:
                return None
            fixed_delta = value[withheld]-like(fixed)[withheld]
            gain = fixed_delta.sum(0)@weights
            observed.append(float(gain))
            if gain < -.5*scale or fixed_delta[:,0].sum()<0.:
                return None
            rivals = (refit(choice,old,mode,material_chart=model,emission_times=True,iterations=35)
                      for mode,model in (("inelastic",AperturePath),("oxygen",None),("hydrogen",None)))
            scores = [like_sum(like(r),withheld,weights) for r in rivals if r is not None and r["count"]==old["count"]]
            if not scores:
                return None
            delta = like_sum(value,withheld,weights)-max(scores)
            if delta <= scale:
                return None
            displaced.append(float(delta))
    finally:
        choice.receiver_weights = saved
    if sum(observed) <= 4.*scale or sum(displaced) <= 4.*scale:
        return None
    return dict(fixed_geometry_forecast=observed,refitted_geometry_forecast=displaced)


def like_sum(field, mask, weights):
    return float(field[mask].sum(0)@weights)


def nominate(choice, records, old, cap, scale):
    from charge_time_merge import independently_illuminated
    from merged_charge_support import merge_assignments
    from receiver_geometry_holdout import ReceiverLikelihood

    old_fraction = old["fractions"]["prompt"]
    likelihood = ReceiverLikelihood(choice)
    current = likelihood(old)
    weights = np.array([2.,2.*choice.time_weight])
    for row in records:
        if (row["count"]!=3 or "_transport" not in row or len(row["_transport"][0])<3
                or row.get("_wall_return_start") is not None
                or point(old,choice.event)-point(row,choice.event)>2.*scale
                or min(cap@row["fractions"]["prompt"][:,1:])<3.*choice.minimum):
            continue
        local = (likelihood(row)-current)@weights
        gains = np.bincount(choice.modules,weights=local)
        if gains.sum()-gains.max(initial=0.) <= 2.*scale:
            continue
        pair, pooled = max(merge_assignments(dict(charges=cap,fractions=row["fractions"]["prompt"]),
                                             old_fraction),key=lambda x:min(x[1]))
        if min(pooled)<.8 or not independently_illuminated(row,pair,choice.event,cap):
            continue
        for ring in pair:
            group = row["_kept"][ring]
            if len(group)==1 and group[0] > 1:
                yield row,group[0],pair
        return


def compare(choice, rows, incoming):
    from charge_time_merge import independently_illuminated
    from merged_charge_support import merge_assignments
    from receiver_dispersion import rescore
    from receiver_geometry_holdout import ReceiverLikelihood

    if incoming not in ("pion","proton") or not rows:
        return []
    event = choice.event
    ordered = sorted(rows,key=lambda row:-point(row,event))
    old = ordered[0]
    if (old["count"]!=2 or "_transport" not in old or old.get("resolved_ring_credit")
            or old.get("visible_charge_credit") or old.get("electron_turn_posterior")
            or len(old["_transport"][0])<2):
        return []
    if not any(row["count"]==3 and "_transport" in row for row in ordered):
        return []
    cap = np.minimum(choice.q,2.)
    scale = np.log(max(2,len(cap)))
    likelihood = None
    selected = []
    for donor, column, _ in nominate(choice,ordered,old,cap,scale):
        if likelihood is None:
            likelihood = ReceiverLikelihood(choice)
            baseline = likelihood(old)
        fitted = list(fit_replacement(choice,ordered,donor,column))
        recalibrated = rescore(choice,[r for r,_ in fitted])
        for r, (_, path) in zip(recalibrated,fitted,strict=True):
            margin = point(r,event)-point(old,event)
            if margin<=np.log(2.) or min(cap@r["fractions"]["prompt"][:,1:])<3.*choice.minimum:
                continue
            local = likelihood(r)-baseline
            charge,timing = local.sum(0)
            gain = np.bincount(choice.modules,weights=2.*(local[:,0]+choice.time_weight*local[:,1]))
            if charge<=0. or timing<=0. or gain.sum()-gain.max(initial=0.)<=4.*scale:
                continue
            pair, retained = max(merge_assignments(dict(charges=cap,fractions=r["fractions"]["prompt"]),
                                                    old["fractions"]["prompt"]),key=lambda x:min(x[1]))
            if min(retained)<.8 or not independently_illuminated(r,pair,event,cap):
                continue
            selected.append((margin,r,path,donor,column,retained,float(gain.sum())))
    if not selected:
        return []
    _, fit, path, donor, column, retained, raw = max(selected,key=lambda row:row[0])
    held = forecasts(choice,ordered,old,donor,column,path,scale)
    if held is None:
        return []
    return [dict(fit,label="detached_pion_replacement_"+fit["label"],
                 detached_pion_replacement=dict(**held,raw_detector_gain=raw,charge_retention=list(retained)))]
