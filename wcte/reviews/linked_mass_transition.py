"""Separate a proton continuation from pion light assigned to the same fitted ring."""

from dataclasses import replace
from functools import lru_cache

import numpy as np

from intervening_hadron_tracks import AperturePath
from linked_pion_tracks import archived_paths
from simultaneous_turns import point


PROTON_HISTORY = ('proton',)*3
CONVERSION = ('proton','proton','pion')


@lru_cache(maxsize=1)
def scan_coordinates():
    from scipy.stats import qmc

    return qmc.Sobol(15,scramble=True,seed=3617).random_base2(11)


def measured_starts(choice, donor, soft):
    from charge_probe import charge_state
    from charge_starts import recoil_start
    from entrance_track import Aperture
    from finite_chains import factory
    from joint_reaction import remainder
    from local_interaction import direction_chart
    from material import material
    from value_only_receiver import kernel

    paths = [p for _,p in archived_paths(donor)]
    proton,pion = material('proton'),material('pion')
    window = Aperture()
    response = donor['_transport'][1][-2:]
    kinetic = [float(proton['energy_at'](1000.*p[9])) for p in paths]
    equivalent = kinetic[-1]*pion['mass']/proton['mass']
    floor = float(pion['energy_at'](pion['margin_mm']))
    spans = np.array([p[9]*p[10] for p in paths])
    axes = np.stack([p[3:6] for p in paths])
    frames = [direction_chart(axis) for axis in axes]
    model = factory(choice.event,choice.model.bg,CONVERSION,3)
    passive = soft[0].sum(1)
    ranked = []
    for sample in scan_coordinates():
        origin = paths[0][:3].copy()
        origin[:2] += .09*(sample[:2]-.5)
        if origin[:2] @ origin[:2] >= (.997*window.radius)**2:
            continue
        directions = np.stack([axis+width*(jitter-.5)@frame for axis,width,jitter,frame in
                               zip(axes,(.065,.22,.61),sample[2:8].reshape(3,2),frames,strict=True)])
        directions /= np.linalg.norm(directions,axis=1,keepdims=True)
        energies = (kinetic[0]*(.88+.27*sample[8]),kinetic[1]*(.86+.27*sample[9]),
                    max(floor+3.,equivalent*(.86+.89*sample[10])))
        ranges = np.array([.001*float(material['range_at'](e)) for material,e in
                           zip((proton,proton,pion),energies,strict=True)])
        lengths = np.minimum(spans*(.70+.75*sample[11:14]),.994*ranges)
        if not np.isfinite(ranges).all() or min(lengths)<.025:
            continue
        widths = [min(np.log(.069),p[11]+.23*(sample[14]-.50)) for p in paths]
        sections = np.column_stack([directions,np.zeros((3,3)),ranges,lengths/ranges,widths])
        local = [np.r_[origin,arc] for arc in sections]
        if any(remainder(a,p,[(b,q)])<0. for a,b,p,q in zip(CONVERSION,CONVERSION[1:],local,local[1:])):
            continue
        x = np.r_[origin,sections.ravel(),response]
        if model.hardware_margin(x)<=1.e-6:
            continue
        _,light,_ = charge_state(model,x,integrate=kernel)
        score = model.obs.score(light+passive,model.ix)[0]
        if np.isfinite(score):
            ranked.append((score,x))
    used = []
    for _,x in sorted(ranked,key=lambda entry:-entry[0]):
        if any(x[21:24]@v[21:24]>.985 and abs(x[18]*x[19]-v[18]*v[19])<.045 for v in used):
            continue
        initial = recoil_start(model,x)
        if initial is None or model.hardware_margin(initial)<=1.e-6:
            continue
        used.append(initial)
        yield initial
        if len(used)>=6:
            return


def fit_candidates(choice, donors, passive):
    from beam_window_light import crosses_hardware
    from causal_track_geometry import refit
    from indirect_light import extend
    from joint_reaction import remainder
    from receiver_dispersion import rescore
    from simultaneous_turns import fit_joint
    from track_coordinates import coarse_search

    for donor in donors:
        for x in measured_starts(choice,donor,passive):
            token = coarse_search.set(None)
            try:
                fit = fit_joint(choice,CONVERSION,x,passive,'inelastic',inelastic_chart=AperturePath)
            finally:
                coarse_search.reset(token)
            if fit is None:
                continue
            timed = refit(choice,fit,'inelastic',emission_times=True,material_chart=AperturePath,iterations=36)
            for candidate in (fit,timed):
                if candidate is None or candidate['count']!=3:
                    continue
                paths = [p for _,p in archived_paths(candidate)]
                if (any(crosses_hardware(p) for p in paths)
                        or any(remainder(a,p,[(b,q)])<0. for a,b,p,q in zip(CONVERSION,CONVERSION[1:],paths,paths[1:]))):
                    continue
                variants = [r for r in (candidate,extend(choice,candidate)) if r is not None and r['count']==3]
                for ready in rescore(choice,variants):
                    yield ready,candidate


def held_predictions(choice, old, donors, selected, transport, scale):
    from causal_track_geometry import refit
    from indirect_light import extend
    from receiver_geometry_holdout import ReceiverLikelihood,receiver_folds

    assignment = receiver_folds(choice.model.active,choice.model.pos)
    detector = ReceiverLikelihood(choice)
    weight = np.array([2.,2.*choice.time_weight])
    templates = [replace(row['_template'],amplitudes=row['_rates'].sum(0)) for row in (old,selected)]
    cap = np.minimum(choice.q,2.)
    reference = selected['fractions']['prompt'][:,1:]
    receiver_weights = choice.receiver_weights
    fixed, moving, repeat = [], [], []
    try:
        for fold in np.unique(assignment):
            held = assignment==fold
            choice.receiver_weights = (~held).astype(float)
            a,b = [choice.fit(t,iterations=25,initial_clocks=r['clocks'])
                   for t,r in zip(templates,(old,selected),strict=True)]
            paths = [refit(choice,r,'inelastic',emission_times=True,material_chart=AperturePath,iterations=28)
                     for r in [*donors,transport]]
            if '_wall_return_start' in selected:
                paths = [extend(choice,x) if x is not None else None for x in paths]
            if any(r is None for r in [a,b,*paths]) or paths[-1]['count']!=3:
                return None
            prompt = held[choice.model.ix]
            new = paths[-1]['fractions']['prompt'][prompt,1:]
            prev = reference[prompt]
            match = 2.*(cap[prompt] @ np.minimum(prev,new))/np.maximum(1.e-15,cap[prompt] @ (prev+new))
            if min(match)<.90:
                return None
            repeat.append(match.tolist())
            fixed.append(float((detector(b)[held]-detector(a)[held]).sum(0)@weight))
            moving.append([float((detector(paths[-1])[held]-detector(r)[held]).sum(0)@weight) for r in paths[:-1]])
    finally:
        choice.receiver_weights = receiver_weights
    moves = np.asarray(moving)
    if min(fixed)<=-scale or sum(fixed)<=3.*scale or min(moves.sum(0))<=3.*scale:
        return None
    if np.count_nonzero(np.min(moves,axis=1)>0.)<2:
        return None
    return dict(held_fixed=fixed,held_refitted=moving,held_partitions=repeat)


def compare(choice, rows, particle):
    from calibrated_receiver_review import interleaving,profile
    from entrance_track import Aperture
    from simultaneous_turns import nuisance
    from within_module_pattern import measure

    if particle!='proton' or not rows:
        return []
    event = choice.event
    ranked = sorted(rows,key=lambda row:-point(row,event))
    old = ranked[0]
    groups = old.get('_kept',())
    if (old['count']!=2 or old.get('_template') is None or len(groups)!=2
            or 1 not in groups[0] or not {3,5}.issubset(groups[1])
            or old.get('visible_charge_credit') or old.get('resolved_ring_credit') or old.get('electron_turn_posterior')):
        return []
    scale = np.log(max(2,len(choice.q)))
    nominal = point(old,event)
    physical = archived_paths(old)
    if tuple(kind for kind,_ in physical)!=PROTON_HISTORY:
        return []
    entrance = physical[0][1]
    port = Aperture()
    if abs(entrance[2]-port.z)>.012 or entrance[5]<.92 or entrance[9]*entrance[10]<.20:
        return []
    contenders = [r for r in ranked if point(r,event)>nominal-5.*scale and r['count']==3]
    if not any(tuple(kind for kind,_ in archived_paths(r))==PROTON_HISTORY for r in contenders):
        return []
    donors = [r for r in ranked if r.get('_transport',[None])[0]==PROTON_HISTORY
              and '_wall_return_start' not in r and not r.get('electron_turn_posterior')]
    if not donors or not any(r['count']==3 for r in donors):
        return []
    if '_wall_return_start' in old:
        direct = old['_template'].shapes[:old['_wall_return_start']]
        if not np.array_equal(donors[0]['_template'].shapes,direct):
            return []
    other = next(r for r in donors if r['count']==3)
    passive = nuisance(donors[0])
    if passive is None or not passive[0].shape[1] or passive[6]:
        return []
    best = max(fit_candidates(choice,donors[:2],passive),key=lambda pair:point(pair[0],event),default=None)
    if best is None:
        return []
    row,geometry = best
    gain = point(row,event)-nominal
    charge = row['charge_by_module']-old['charge_by_module']
    time = row['joint_by_module']-old['joint_by_module']-charge
    raw = 2.*(charge+choice.time_weight*time)
    if (gain<=3.*scale or charge.sum()<=scale or time.sum()<=scale
            or raw.sum()-raw.max(initial=0.)<=2.*scale or min(v['gate_pmt_support'] for v in row['neighborhoods'])<3.*choice.minimum):
        return []
    previous,new = (r['fractions']['prompt'][:,1:] for r in (old,row))
    cap = np.minimum(choice.q,2.)
    same = np.column_stack([new[:,0],new[:,1:].sum(1)])
    retained = (cap @ np.minimum(previous,same))/(cap @ previous)
    pooled = (cap @ np.minimum(previous,same)).sum()/(cap @ previous).sum()
    exclusive = cap @ np.maximum(0.,new[:,1:]-new[:,1:][:,::-1])
    if retained[0]<.95 or retained[1]<.75 or pooled<.89 or min(exclusive)<3.*choice.minimum:
        return []
    base,option = measure(choice,old),measure(choice,row)
    if base is None or option is None:
        return []
    shape_charge,shape_joint = np.subtract(option,base)
    shape_time = shape_joint-shape_charge
    pattern = 2.*(shape_charge+choice.time_weight*shape_time)
    if shape_charge.sum()<=0. or shape_time.sum()<=0. or pattern.sum()-pattern.max(initial=0.)<=scale:
        return []
    active = choice.model.active
    layouts = interleaving(choice.model),(active//100+active%100)%2
    shared = gain + profile(choice,row,layouts) - profile(choice,old,layouts)
    if min(shared)<=2.*scale:
        return []
    independent = held_predictions(choice,old,[donors[0],other],row,geometry,scale)
    if independent is None:
        return []
    proof = dict(**independent,gain=float(gain),retained=retained.tolist(),exclusive_capped_pe=exclusive.tolist(),
                 independent_pattern=float(pattern.sum()-pattern.max(initial=0.)),interleaved_forecast=shared.tolist())
    return [dict(row,label='linked_mass_transition_'+row['label'],linked_mass_transition=proof)]
