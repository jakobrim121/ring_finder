"""Resolve multiple conversion sites together while accounting for competing light and finite shower depths."""
from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import qmc

from conversion_cascade_fit import spectrum
from conversion_light import response
from local_interaction import direction_chart
from material import material
from pair_conversion_evidence import arm_fields, interp, pair_probability, pair_spectrum, sharing
from ridge_cascade import omit
from simultaneous_turns import point


def modes(choice, records, soft_optics, origins, calibration):
    from optical_calorimeter import energy_yield
    es, _, light = energy_yield()
    lookup = {}
    for shape, options in soft_optics.items():
        if shape not in origins:
            continue
        geo, i = origins[shape]
        axis = np.asarray(geo['axes'][i])
        eff, length = calibration[shape]
        pos = np.asarray(geo['vertices'][i])*.001 + .5*length*axis
        for _, field, _, _, _ in options:
            lookup[field.tobytes()] = (pos,axis,eff,None)
    for r in records:
        spot = r.get('_conversion_spot')
        if spot is not None:
            s = r['_template'].shapes[-1]
            lookup[s.tobytes()] = (spot['position'],spot['axis'],None,spot['energy'])
    best = {}
    for trial in records:
        t = trial.get('_template')
        if t is None:
            continue
        spots = []
        held = {c for g in trial.get('_kept',t.core_groups) for c in g}
        for c in range(1,len(t.amplitudes)):
            if c in held:
                continue
            origin = lookup.get(t.shapes[c].tobytes())
            if origin is None:
                continue
            # These are independently fitted optical sites. Replacing a
            # common charged-particle clock here would remove the parent too.
            if np.count_nonzero(t.intensity_groups==t.intensity_groups[c])!=1 or np.count_nonzero(t.time_groups==t.time_groups[c-1])!=1:
                continue
            pos, ax, acceptance, known = origin
            e = float(known if known is not None else np.interp(trial['_rates'][:,c].sum()/max(acceptance,1.e-30),light,es))
            if e <= 8.:
                continue
            spots.append((c,np.asarray(pos),np.asarray(ax),e,float(trial['clocks'][t.time_groups[c-1]])))
        if not spots:
            continue
        n=len(spots)
        q=point(trial,choice.event)
        if n not in best or q>best[n][0]:
            best[n]=q,trial,spots
    return sorted(best.values(), key=lambda entry:-entry[0])[:2]


@lru_cache(maxsize=1)
def incident_spectrum():
    energy,co,form,*_=spectrum()
    _,_,pair=pair_spectrum()
    mix=np.array([pair_probability(float(e)) for e in energy])
    return energy,co,np.ascontiguousarray(mix[:,None]*pair+(1.-mix[:,None])*form.sum(0))


def fit_centers(choice, parent, spots, *, independent=False):
    from selected_pulse import score_for_centers
    from wctering.likelihood.geometry import NORMALS,UPPER
    m=choice.model
    s=choice.selection
    old=parent if independent else omit(parent,[c for c,*_ in spots],6*len(spots))
    t=old['_template']
    base=old['_rates']
    clock=t.center+old['clocks'][t.time_groups]
    likelihood = score_for_centers(s, clock)
    energy,co,shapes=incident_spectrum()
    axes=[a for _,p,a,e,tt in spots]
    frames=[direction_chart(a) for a in axes]
    geometry=np.ascontiguousarray(m.pos*.001)
    n=len(spots)
    initial=np.array([[*p,0.,0.,np.log(np.clip(e,energy[0],energy[-1])),tt] for _,p,a,e,tt in spots])
    bounds=([(-1.95,1.95)]*3+[(-1.5,1.5)]*2+[(np.log(energy[0]),np.log(energy[-1])),(s.gate[0]-26.,s.gate[1]+3.)])*n+[(-3.,1.5),(-1.,.8)]
    def evaluate(x,report=False):
        sources=x[:-2].reshape(n,7)
        background=base*np.r_[np.exp(x[-2]),np.full(base.shape[1]-1,np.exp(x[-1]))]
        rates=[];times=[];derivatives=[];barrier=0.
        grad=np.zeros_like(x)
        for j,(v,a,frame) in enumerate(zip(sources,axes,frames)):
            r,tm,d,dt=response(v,a,frame,geometry,m.normals,energy,co,shapes,m.response)
            rates.append(r);times.append(tm);derivatives.append((d,dt))
            wall=np.maximum(NORMALS@v[:3]-UPPER+.001,0.)
            barrier+=wall@wall;grad[7*j:7*j+3]-=4.e5*wall@NORMALS
        full=np.column_stack([background,*rates])
        tt=np.column_stack([clock,*times])
        logj,dr,dt=likelihood(full,tt)
        logq,neg=m.obs.score(full.sum(1),m.ix)
        wt=choice.time_weight;v=wt*logj.sum()+(1.-wt)*logq-2.e5*barrier
        if report:return v,background,barrier
        jac=wt*dr-(1.-wt)*neg[:,None]
        edge=base.shape[1]
        for j,(d,tder) in enumerate(derivatives):
            it=7*j;u=wt*dt[:,edge-1+j]
            grad[it:it+6]+=jac[:,edge+j]@d
            grad[it:it+3]+=u@tder
            grad[it+6]+=u.sum()
        grad[-2]+=jac[:,0]@background[:,0]
        grad[-1]+=(jac[:,1:edge]*background[:,1:]).sum()
        return -v/m.total,-grad/m.total
    best=None
    for boost in (1.,2.):
        start=initial.copy()
        start[:,5]=np.clip(start[:,5]+np.log(boost),np.log(energy[0]),np.log(energy[-1]))
        x=np.r_[start.ravel(),0.,0.]
        sol=minimize(evaluate,x,jac=True,method='L-BFGS-B',bounds=bounds,
                     options=dict(maxiter=36,ftol=2.e-8,gtol=8.e-6,maxls=15))
        value,bg,gap=evaluate(sol.x,True)
        if gap<1.e-5 and np.isfinite(value) and (best is None or value>best[0]):
            best=value,bg,sol.x
    if best is None:return None
    value,bg,x=best
    sites=[]
    for v,a,frame in zip(x[:-2].reshape(n,7),axes,frames):
        direction=a+v[3:5]@frame
        sites.append((v[:3],direction/np.linalg.norm(direction),float(np.exp(v[5])),v[6]))
    return old,bg,sites


def arm_options(choice, site):
    from cascade_visible_light import material_table
    from charge_starts import allowed_chord
    from wctering.seeding.coherent_timing import C
    es,co,shapes,_,_,_,centroid=spectrum()
    m=material('electron')
    minimum=m['energy_at'](m['margin_mm'])
    pos,axis,e,clock=site
    pair_p=pair_probability(e)
    frac,weight=sharing()
    modes=[((e,),1.-pair_p)]
    available=max(0.,e-2.*m['mass'])
    modes.extend(((available*(1.-f),available*f),pair_p*p) for f,p in zip(frac,weight))
    opts=[]
    for energies,prior in modes:
        if prior<=1.e-10:continue
        active=np.array([en for en in energies if en>es[0]])
        if not len(active):continue
        angular=[np.trapz(interp(es,shapes.sum(0),en),co) for en in active]
        if sum(angular)<=1.e-8:continue
        birth=pos-np.average(np.interp(active,es,centroid),weights=angular)*.001*axis
        chord=allowed_chord(birth,axis)
        if chord is None or chord[0]>.002:continue
        rates=[];times=[];paths=[]
        for j,en in enumerate(active):
            field=arm_fields(choice.model,birth,axis,en)
            if field is None:continue
            u,tm=field
            if en>minimum:
                ran=float(m['range_at'](en))*.001
                paths.append((len(rates),np.r_[birth,axis,np.zeros(3),ran,min(1.,max(.0001,chord[1])/ran),np.log(.045)]))
            rates.extend(u);times.extend(tm)
        if not rates:continue
        raw=np.stack(rates);arrival=np.stack(times)
        p0=material_table()[-1].mean(0)[1]
        phases=[np.average(interp(es,p0,en),weights=np.maximum(1.e-19,np.trapz(np.stack([interp(es,part,en) for part in shapes]),co,axis=1))) for en in active]
        ct=float(clock-np.average(phases,weights=angular)/C)
        opts.append((float(prior),raw,arrival,ct,paths))
    return opts


@lru_cache(maxsize=16)
def nodes(n):
    return qmc.Sobol(n,scramble=True,seed=46021).random_base2(5)


def combinations(options):
    from itertools import product
    if any(len(o)==0 for o in options):return []
    if np.prod([len(o) for o in options])<=72:
        return [(idx,float(np.prod([o[i][0] for o,i in zip(options,idx)]))) for idx in product(*(range(len(o)) for o in options))]
    # Multiple pair-energy integrals share one deterministic low-discrepancy rule.
    # Lost prior mass corresponds to shower configurations leaving the water.
    weights=[np.cumsum([row[0] for row in o]) for o in options]
    p=nodes(len(options))
    indices=np.column_stack([np.searchsorted(w/w[-1],p[:,j]) for j,w in enumerate(weights)])
    names,counts=np.unique(indices,return_counts=True,axis=0)
    total=np.prod([w[-1] for w in weights])
    return [(tuple(i),float(c/len(p)*total)) for i,c in zip(names,counts)]


def compare_configuration(choice, old, bg, sites):
    from prompt_ownership import ownership
    sel=choice.selection;m=choice.model;t=old['_template']
    opts=[arm_options(choice,site) for site in sites]
    common=t.center+old['clocks'][t.time_groups]
    modes={}
    def build(index):
        light=[bg.T];time=[];dt=[];paths=[];gains=[];timegroup=[]
        cursor=len(t.amplitudes)
        for h,(o,j) in enumerate(zip(opts,index)):
            _,rate,timer,phase,arms=o[j]
            light.append(rate);time.append(timer);dt.append(timer+phase)
            gains.extend([h]*len(rate));timegroup.extend([h]*len(rate))
            paths.extend([((cursor+c,),p) for c,p in arms])
            cursor+=len(rate)
        return np.vstack(light).T,np.vstack(time).T,np.vstack(dt).T,paths,np.asarray(gains,int),np.asarray(timegroup,int)
    for index,weight in combinations(opts):
        field,time,abs_time,paths,ag,tg=build(index)
        groups=(*old['_kept'],*(g for g,p in paths))
        if not groups or field.shape[1]>=63:continue
        masks=np.array([sum(1<<int(j) for j in g) for g in groups],np.int64)
        clocks=np.column_stack([common,abs_time])
        q=m.obs.score(field.sum(1),m.ix)[0]
        joint=sel.score(field,clocks)[0].sum()
        val=(1.-choice.time_weight)*q+choice.time_weight*joint
        _,pres=ownership(sel.time,sel.gate,field[m.ix],clocks[m.ix],sel.width[m.ix],m.obs.offsets,m.obs.coefficients,masks)
        k=int((pres.sum(0)>=choice.minimum).sum())
        modes.setdefault(k,[]).append((val,np.log(weight),index))
    out=[]
    for k,subset in modes.items():
        raw,_,index=max(subset,key=lambda row:row[0]+row[1])
        field,time,_,paths,idx,gr=build(index)
        amps=field.sum(0);edge=len(t.amplitudes)
        gid=1+max(t.intensity_groups)
        lim=dict(t.limits)
        for h in np.unique(idx):
            total=amps[edge:][idx==h].sum();lim[gid+h]=(total,total)
        groups=(*old['_kept'],*(g for g,p in paths))
        tmp=replace(t,label='joint_shower_sites',shapes=np.vstack([t.shapes,field[:,edge:].T/np.maximum(1.e-30,amps[edge:,None])]),
                    amplitudes=amps,center=np.column_stack([t.center,time]),core_groups=groups,limits=lim,
                    intensity_groups=np.r_[t.intensity_groups,gid+idx],time_groups=np.r_[t.time_groups,len(old['clocks'])+gr],
                    dimensions=t.dimensions+6*len(sites))
        r=choice.fit(tmp,iterations=24)
        if r is None:continue
        used=[j for j,h in enumerate(r['neighborhoods']) if h['gate_pmt_support']>=choice.minimum]
        if len(used)!=k:continue
        r['count']=k;r['_kept']=tuple(groups[j] for j in used)
        r['neighborhoods']=[r['neighborhoods'][j] for j in used]
        for name,p in r['fractions'].items():
            p=p[:,1+np.asarray(used,int)]
            r['fractions'][name]=np.column_stack([1.-p.sum(1),p])
        r['_electron_paths']=[*old.get('_electron_paths',[]),*paths]
        r['_shower_sites']=[(edge+np.flatnonzero(idx==h),site) for h,site in enumerate(sites) if np.any(idx==h)]
        for key in ('_transport','_hard_dimension'):
            if key in old:r[key]=old[key]
        r['scattering_cost']=old['scattering_cost']+2.*(raw-logsumexp([v+p for v,p,i in subset]))
        out.append(r)
    return out


def compare(choice,records,soft,origins,calibration):
    out=[]
    for q,trial,spots in modes(choice,records,soft,origins,calibration):
        fit=fit_centers(choice,trial,spots)
        if fit is not None:
            out.extend(compare_configuration(choice,*fit))
    return out
