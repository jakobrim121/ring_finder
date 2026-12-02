"""Compare a measured shower history with a physically closed charged chain."""

from dataclasses import replace

import numpy as np


def history(choice, lead, rows, particle):
    from entrance_track import Aperture
    from linked_pion_tracks import archived_paths
    from simultaneous_turns import point

    maximum = point(lead,choice.event)
    aperture = Aperture()
    for row in rows:
        if maximum-point(row,choice.event)>4.*np.log(max(2,len(choice.q))):
            return None
        sequence = archived_paths(row)
        if (len(sequence)<3 or sequence[0][0]!=particle or not row.get('_shower_sites')
                or any(kind!='electron' for kind,_ in sequence[1:])):
            continue
        primary = sequence[0][1]
        if (abs(primary[2]-aperture.z)>.013 or np.linalg.norm(primary[:2])>aperture.radius+.01
                or primary[5]<.92):
            continue
        chain = [r for _,r in sequence[1:]]
        span = np.array([p[9]*p[10] for p in chain])
        # Use the longitudinal scale and direction measured over a continuous
        # run of nearly aligned fitted pieces.
        main = chain[int(span.argmax())]
        aligned = [p for p in chain if main[3:6]@p[3:6]>.942]
        if len(aligned)!=len(chain) or len(aligned)<2:
            continue
        length = sum(p[9]*p[10] for p in aligned[:-1])
        length += .20*aligned[-1][9]*aligned[-1][10]
        candidates = []
        for _,(site,axis,_,_) in row['_shower_sites']:
            if axis @ main[3:6]>.95:
                continue
            center = primary[:3]+primary[9]*primary[10]*primary[3:6]+length*main[3:6]
            if (site-center)@axis < .025:
                continue
            candidates.append((np.asarray(site),np.asarray(axis)))
        if candidates:
            return primary,main,length,candidates
    return None


def seeds(choice, particles, baseline, donor):
    from charge_probe import charge_state
    from charge_starts import allowed_chord, recoil_start
    from entrance_track import Aperture
    from finite_chains import factory
    from local_interaction import direction_chart
    from material import material
    from value_only_receiver import kernel

    aperture = Aperture()
    model = factory(choice.event,choice.model.bg,particles,3)
    carrier,pivot,distance,sites=donor
    beam = material(particles[0])
    pion = material('pion')
    floor = float(pion['energy_at'](pion['margin_mm']))
    exposure = np.log(choice.model.response)
    diffuse = np.log(max(1.,baseline['_rates'][:,0].sum()))
    angle = np.log(np.radians(1.2))
    measures = []
    shift = [np.zeros(2), *[axis*amount for axis in np.r_[np.eye(2),-np.eye(2)] for amount in (.035,.066)]]
    for aperture_shift in shift:
        start = carrier[:3].copy()
        start[:2] += aperture_shift
        start[2] = aperture.z
        if np.linalg.norm(start[:2]) >= aperture.radius-.0001:
            continue
        for first_fraction in (.72,.88,1.02):
            first = carrier.copy()
            first[6:9] = 0.
            first[10] *= first_fraction
            point = start + first[9]*first[10]*first[3:6]
            initial_energy = float(beam['energy_at'](1000.*first[9]*(1.-first[10])))
            first[11] = angle
            for fraction in (.78,.93):
                capacity = .001*float(pion['range_at'](fraction*initial_energy))
                for length in distance*np.array([.82,1.,1.22,1.40]):
                    if not .04 < length < .96*capacity:
                        continue
                    u = pivot[3:6]
                    next_end = point+length*u
                    middle = np.r_[u,np.zeros(3),capacity,length/capacity,angle]
                    remaining = float(pion['energy_at'](1000.*(capacity-length)))
                    for observed, direction in sites:
                        candidates = [direction]
                        displacement = observed-next_end
                        if displacement@direction>.06:
                            d = displacement/np.linalg.norm(displacement)
                            candidates.extend([d,(direction+d)/np.linalg.norm(direction+d)])
                        for tangent in direction_chart(direction):
                            candidates.extend([.9659*direction+.2588*tangent,.9659*direction-.2588*tangent])
                        for v in candidates:
                            v = v/np.linalg.norm(v)
                            if v@u>.97:
                                continue
                            boundary = allowed_chord(next_end,v)
                            if boundary is None or boundary[0]>.002:
                                continue
                            for last_fraction in (.66,.84,.96):
                                e = last_fraction*remaining
                                if e<floor+6.:
                                    continue
                                ran = .001*float(pion['range_at'](e))
                                for length3 in (.19,.32,.48):
                                    actual = min(.99*ran,.97*boundary[1],length3)
                                    if actual < .04:
                                        continue
                                    theta = np.r_[start,first[3:],middle,v,np.zeros(3),ran,actual/ran,angle,exposure,diffuse]
                                    value,_,_ = charge_state(model,theta,integrate=kernel)
                                    measures.append((value,theta))
    distinct = []
    for value,start in sorted(measures,key=lambda r:-r[0]):
        if any(np.linalg.norm(start[:2]-a[:2])<.032 and start[21:24]@a[21:24]>.982
               and abs(start[18]*start[19]-a[18]*a[19])<.08 for a in distinct):
            continue
        physical = recoil_start(model,start)
        if physical is None or model.hardware_margin(physical)<=1.e-6:
            continue
        distinct.append(physical)
        yield value,physical
        if len(distinct)>=7:
            return


def soft_emission(choice, base, old, alternatives):
    from bounded_contour_review import angular_table
    from conversion_light import attach, fit_spot, point_seeds
    from material import material
    from module_point_vertices import measure

    model = choice.model
    field = base['_rates']
    template = base['_template']
    timing = template.center + np.asarray(base['clocks'])[template.time_groups]
    intensity = field.sum(1)
    _,gradient = model.obs.score(intensity,model.ix)
    positive = np.maximum(0.,-intensity[model.ix]*gradient[model.ix])
    missing = base['fractions']['prompt'][:,0]
    requested = np.minimum(1.,positive/np.maximum(.5,choice.q))*missing
    pools = [requested]
    points = []
    for row in [old,*alternatives[:3]]:
        for cols,(position,_,_,_) in row.get('_shower_sites',()):
            points.append(np.asarray(position))
            other = row['_rates'][model.ix]
            posterior = other[:,cols].sum(1)/np.maximum(1.e-20,other.sum(1))
            weights = np.minimum(requested,posterior)
            if choice.q@weights>.50*choice.minimum:
                pools.append(weights)
    water = material('electron')
    boundary = float(water['energy_at'](water['margin_mm']))
    initial = []
    for share in pools[:4]:
        if choice.q@share<.65*choice.minimum:
            continue
        measured = measure(choice.event,share)
        new = list(points)
        if measured is not None:
            xyz,time,angular,_ = measured
            for scale in (0.,.6,1.):
                new.extend(xyz[np.argsort(-(time+scale*angular))[:4]])
        weighted = choice.q*share
        mean = .001*np.average(choice.event.pmt_positions_mm,axis=0,weights=weighted)
        normal = mean/max(.1,np.linalg.norm(mean))
        new.extend(mean-scale*normal for scale in (.12,.23,.41))
        initial.extend(point_seeds(choice,share,field,timing,new)[:4])
    unique = []
    for _,x,u,_ in sorted(initial,key=lambda row:-row[0]):
        if any(np.linalg.norm(x[:3]-z)<.13 and u@v>.97 for z,v in unique):
            continue
        unique.append((x[:3],u))
        for scale in (.65,1.):
            for ceiling in (.48*boundary,.999*boundary):
                shaped = None if scale==1. else angular_table(scale)
                spot = fit_spot(choice,base,None,(),maximum=ceiling,spectrum=shaped,
                                start=dict(position=x[:3],axis=u,energy=np.exp(x[5]),clock=x[6]))
                if spot is None:
                    continue
                previous = base.get('_conversion_spot')
                if previous is not None and np.linalg.norm(spot['position']-previous['position'])<.08:
                    continue
                row = attach(choice,base,spot)
                if row is not None and row['count']==base['count']:
                    if scale!=1.:
                        dimension = row['dimension']+1
                        row = dict(row, dimension=dimension,
                                   _template=replace(row['_template'],dimensions=dimension))
                    yield row
        if len(unique)==6:
            break


def charged_histories(choice, parts, coordinates, soft):
    from beam_window_light import crosses_hardware
    from causal_track_geometry import refit
    from chain_sources import paths
    from indirect_light import extend
    from joint_reaction import remainder
    from linked_pion_tracks import SurveyedInelasticPath
    from simultaneous_turns import fit_joint

    initial = fit_joint(choice,parts,coordinates,soft,'inelastic',inelastic_chart=SurveyedInelasticPath)
    if initial is None:
        return
    timed = refit(choice,initial,'inelastic',emission_times=True,material_chart=SurveyedInelasticPath)
    for row in (initial,timed):
        if row is None or row['count']!=3:
            continue
        geom = [p for p,_ in paths(row['parameters'][:-2])]
        if any(crosses_hardware(p) for p in geom):
            continue
        if any(remainder(kind,a,[('pion',b)])<-.02 for kind,a,b in zip(parts,geom,geom[1:])):
            continue
        yield row
        reflected = extend(choice,row)
        if reflected is not None and reflected['count']==3:
            yield reflected


def retains_light(choice, before, candidate):
    light = 1.-candidate['fractions']['prompt'][:,0]
    capped = np.minimum(choice.q,2.)
    pool = before.sum(1)
    available = capped @ np.minimum(before,light[:,None])
    return (np.all(available>=.90*(capped@before))
            and capped@np.minimum(light,pool)>=.90*(capped@pool))


def evidence(choice, incumbent, candidate):
    charge = candidate['charge_by_module'] - incumbent['charge_by_module']
    joint = candidate['joint_by_module'] - incumbent['joint_by_module']
    timing = joint-charge
    by_module = 2.*(charge+choice.time_weight*timing)
    return float(by_module.sum()),float(by_module.sum()-by_module.max(initial=0.)),float(charge.sum()),float(timing.sum())


def compare(choice, rows, particle):
    """Accept a simpler charged history only when the raw held-out PMTs support it."""
    from aperture_guided_recoil import pair_agrees
    from calibrated_receiver_review import interleaving, profile
    from receiver_dispersion import rescore
    from simultaneous_turns import point
    from within_module_pattern import measure

    if particle not in ('pion','proton'):
        return []
    event = choice.event
    ranked = sorted(rows,key=lambda r:-point(r,event))
    incumbent = ranked[0]
    if (incumbent['count']<4 or '_template' not in incumbent or incumbent.get('visible_charge_credit')
            or incumbent.get('resolved_ring_credit')):
        return []
    observed = history(choice,incumbent,ranked,particle)
    if observed is None:
        return []
    parts = particle,'pion','pion'
    detector = choice.model
    fields = np.empty((len(detector.pos),0))
    groups = np.empty(0,dtype=int)
    soft = fields,fields,groups,groups,{},0,(),fields.T
    threshold = np.log(max(2,len(choice.q)))
    score = point(incumbent,event)
    prior = incumbent['fractions']['prompt'][:,1:]
    found = []
    for _,position in seeds(choice,parts,incumbent,observed):
        found.extend(charged_histories(choice,parts,position,soft))
    verified = [row for row in rescore(choice,found) if retains_light(choice,prior,row)]
    finalists = sorted((r for r in verified if evidence(choice,incumbent,r)[0]>-10.*threshold),
                       key=lambda r:-point(r,event))
    if not finalists:
        return []

    # Profile the same charged history again with its already measured
    # geometry before introducing a small independent optical contribution.
    geometry = next(r['_transport'][1] for r in finalists if '_transport' in r) if any(
        '_transport' in r for r in finalists) else None
    if geometry is not None:
        centered = rescore(choice,list(charged_histories(choice,parts,geometry,soft)))
        finalists.extend(r for r in centered if retains_light(choice,prior,r))
        finalists.sort(key=lambda r:-point(r,event))
    showers = [row for row in ranked if row.get('_shower_sites')]
    observed_profile = None

    def validate(candidates):
        nonlocal observed_profile
        promising = []
        for row in candidates:
            raw, outside, charge, timing = evidence(choice,incumbent,row)
            if (raw>threshold and outside>threshold and charge>0. and timing>0.
                    and point(row,event)-score>2.*threshold and retains_light(choice,prior,row)):
                promising.append((raw,row))
        if not promising:
            return None
        if observed_profile is None:
            ids = detector.active
            layouts = interleaving(detector),(ids//100+ids%100)%2
            observed_profile = layouts, profile(choice,incumbent,layouts), measure(choice,incumbent)
        layouts, first_profile, pattern = observed_profile
        for raw,row in sorted(promising,key=lambda result:-point(result[1],event))[:4]:
            held = raw + profile(choice,row,layouts)-first_profile
            if min(held)>threshold and pair_agrees(choice,incumbent,row,pattern):
                return dict(row,label='charged_chain_with_bounded_light_'+row['label'],
                            charged_chain_with_bounded_light=dict(raw_gain=raw,held_out=held.tolist()))
        return None

    best = validate(finalists)
    if best is not None:
        return [best]
    bases = []
    for base in finalists:
        # Compare one direct and one reflected solution. Repeated starts
        # at the same likelihood basin need no further optical fit.
        signature = (base['label'].startswith('wall_return_'),'emission_time' in base['label'])
        if signature in bases:
            continue
        bases.append(signature)
        pulse = rescore(choice,list(soft_emission(choice,base,incumbent,showers)))
        candidate = validate(pulse)
        if candidate is not None:
            return [candidate]
        pulse.sort(key=lambda r:-point(r,event))
        independent = []
        for first in pulse:
            site = first['_conversion_spot']['position']
            if any(np.linalg.norm(site-previous)<.15 for previous in independent):
                continue
            independent.append(site)
            second = rescore(choice,list(soft_emission(choice,first,incumbent,showers)))
            candidate = validate(second)
            if candidate is not None:
                return [candidate]
            if len(independent)==2:
                break
        if len(bases)==4:
            break
    return []
