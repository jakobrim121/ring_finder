"""Replace an overpartitioned light field with a measured connected charged path."""

from itertools import product

import numpy as np

def paths_from(rows, incoming, port):
    from chain_sources import paths

    start, end = [], []
    for row in rows:
        fields = dict(row.get('_wall_direct_geometry', {}))
        for c, (kind,p,_) in row.get('_ridge_paths',{}).items():
            fields.setdefault(c,(kind,p))
        if transport := row.get('_transport'):
            kinds, x = transport
            for i, ((p,_),kind) in enumerate(zip(paths(np.asarray(x)[:-2]),kinds,strict=True)):
                fields.setdefault(1+2*i,(kind,p))
        for index, (kind,p) in fields.items():
            if (index==1 and kind==incoming and abs(p[2]-port.z)<.012 and p[5]>.95
                    and p[9]*p[10]>.15):
                if not any(np.linalg.norm(p[:3]-q[:3])<.045 and p[3:6]@q[3:6]>.995 for q in start):
                    start.append(p)
            if (kind=='pion' and p[2]>port.z+.68 and p[5]<.6 and p[9]*p[10]>.045
                    and any(index in g for g in row.get('_kept',()))):
                if not any(np.linalg.norm(p[:3]-q[:3])<.09 and p[3:6]@q[3:6]>.985 for q in end):
                    end.append(p)
    return start[:3],end[:3]


def coarse(choice, old, particle, early, late):
    from charge_probe import charge_state
    from charge_starts import recoil_start
    from finite_chains import factory
    from material import material
    from staged_physics.primary import Aperture
    from value_only_receiver import kernel

    parts = (particle, 'pion', 'pion')
    model = factory(choice.event,choice.model.bg,parts,4)
    water = material('pion')
    port = Aperture()
    normal = np.array([0.,0.,1.])
    survey = early.copy()
    survey[:2] *= min(1.,port.radius/max(1.e-12,np.linalg.norm(survey[:2])))
    survey[2] = port.z
    survey[6:9] = 0.
    stop = late.copy()
    stop[6:9] = 0.
    gain = np.log(model.response)
    sky = np.log(max(1.,old['_rates'][:,0].sum()))
    tested = []
    for tilt, cut, dz, tail, remaining in product((0.,.55),(.22,.35,.48,.62),(-.31,-.20,-.10,.02),
                                                (.62,.93),(.40,.76,1.06)):
        first = survey.copy()
        axis = tilt*survey[3:6] + (1.-tilt)*normal
        first[3:6] = axis/np.linalg.norm(axis)
        length0 = min(.94*first[9],cut)
        first[10] = length0/first[9]
        birth = first[:3] + length0*first[3:6]
        contact = stop[:3] + dz*normal
        segment = contact-birth
        length = np.linalg.norm(segment)
        if length < .48:
            continue
        span = min(.97*water['maximum_range_mm']/1000., length+remaining)
        if span<=length:
            continue
        middle = np.r_[segment/length,np.zeros(3),span,length/span,first[11]]
        final = stop.copy()
        final[10] *= tail
        x = np.r_[first,middle,final[3:],gain,sky]
        score = charge_state(model,x,integrate=kernel)[0]
        tested.append((score,x))
    selected = []
    for score,x in sorted(tested,key=lambda row:-row[0]):
        if any(abs(x[9]*x[10]-v[1][9]*v[1][10])<.08 and x[12:15]@v[1][12:15]>.998 for v in selected):
            continue
        feasible = recoil_start(model,x)
        if feasible is not None and model.hardware_margin(feasible)>1.e-6:
            selected.append((score,feasible))
        if len(selected)>=4:
            break
    return [(score,parts,p) for score,p in selected]


def retained_light(choice, incumbent, particles, start):
    from charge_probe import charge_state
    from finite_chains import factory
    from matched_beam_continuation import matched_scene
    from value_only_receiver import kernel

    model = factory(choice.event,choice.model.bg,particles,8)
    _, positive, _ = charge_state(model,start,integrate=kernel)
    positive = np.maximum(0.,positive[model.ix] - np.exp(start[-1])*model.bg[model.ix])
    previous = incumbent['_rates'][model.ix,0]
    seen = positive/np.maximum(1.e-20,positive+previous)
    scene = matched_scene(choice,incumbent,seen)
    if scene is not None:
        return scene[0]
    return None


def supports_track(choice, incumbent, candidate):
    from simultaneous_turns import point

    q = choice.q
    old, new = (r['fractions']['prompt'] for r in (incumbent,candidate))
    retained = q @ np.minimum(old[:,1:],(1.-new[:,0])[:,None])
    if np.any(retained < .85*(q @ old[:,1:])):
        return False
    fresh = q*np.maximum(0.,old[:,0]-new[:,0])
    modules = np.bincount(choice.event.pmt_ids//100,weights=fresh)
    if fresh.sum() < 3.*choice.minimum or fresh.sum()**2 < 6.*(modules@modules):
        return False
    charge = candidate['charge_by_module']-incumbent['charge_by_module']
    joint = candidate['joint_by_module']-incumbent['joint_by_module']
    gains = 2.*(.65*charge+.35*joint)
    greatest = int(gains.argmax())
    score = point(candidate,choice.event)-point(incumbent,choice.event)
    return (score >= 3.*np.log(max(2,len(q))) and score-gains[greatest] >= np.log(max(2,len(q)))
            and charge.sum() > charge[greatest])


def compare(choice, incumbent, records, incoming):
    from beam_window_light import crosses_hardware
    from chain_sources import paths
    from entrance_track import Aperture, EntranceChart
    from indirect_light import extend
    from receiver_dispersion import rescore
    from simultaneous_turns import fit_joint, point

    if (incoming not in ('pion','proton') or incumbent['count'] < 5 or not incumbent.get('electron_turn_posterior')
            or choice.q @ incumbent['fractions']['prompt'][:,0] < 3.*choice.minimum):
        return []
    template = incumbent['_template']
    retained = incumbent.get('_kept', template.core_groups)
    if incumbent['count'] - len(retained) < 2:
        return []
    port = Aperture()
    rows = sorted(records,key=lambda row:-point(row,choice.event))
    entrance, outgoing = paths_from(rows,incoming,port)
    seeds = [s for a,b in product(entrance,outgoing) for s in coarse(choice,incumbent,incoming,a,b)]
    empty = np.empty((len(choice.model.pos),0))
    index = np.zeros(0,dtype=int)
    regenerated = empty,empty,index,index,{},0,(),empty.T
    accepted = []

    def surveyed(model, start):
        return EntranceChart(model,start,port)

    for _,parts,seed in sorted(seeds,key=lambda row:-row[0])[:3]:
        retained = retained_light(choice,incumbent,parts,seed)
        for soft in (regenerated,retained):
            if soft is None:
                continue
            fit = fit_joint(choice,parts,seed,soft,False,track_chart=surveyed)
            if fit is None or fit['count']!=3 or np.linalg.norm(fit['parameters'][:2]) > port.radius+1.e-6:
                continue
            if any(crosses_hardware(p) for p,_ in paths(fit['parameters'][:-2])):
                continue
            for candidate in rescore(choice,[x for x in (fit,extend(choice,fit)) if x is not None and x['count']==3]):
                if supports_track(choice,incumbent,candidate):
                    accepted.append(dict(candidate,label='bridged_pion_'+candidate['label']))
    return [max(accepted,key=lambda row:point(row,choice.event))] if accepted else []
