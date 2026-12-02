"""Look for a countable particle in light attributed to a conversion or to diffuse illumination."""
from dataclasses import replace
import numpy as np
from simultaneous_turns import point


def modes(choice,base,origins,axes):
    from branch_emission import directions,scan
    from charge_starts import weighted_quantile
    from photon_partition import photon_numbers
    from timed_charged_light import projected_aperture
    from timed_small_circles import sample_axes
    from wctering.seeding.coherent_timing import C,N_GROUP
    m=choice.model;events=choice.event;sel=choice.selection
    field=base['_rates'];temp=base['_template'];mu=field.sum(1)
    times=temp.center+np.asarray(base['clocks'])[temp.time_groups]
    _,grad=m.obs.score(mu,m.ix)
    q=photon_numbers(m.q);fraction=base['fractions']['prompt'][:,0]
    # Give the search positive residuals as well as light assigned to a
    # diffuse component. The absolute likelihood below still includes every PMT.
    unexplained=np.maximum(fraction*q,np.clip(-grad[m.ix]*mu[m.ix],0.,5.))
    if unexplained.sum()<choice.minimum:return []
    info=(1.-m.obs.r)/(1.+1./m.obs.shape)/np.maximum(mu,.045)
    modules=np.unique(events.pmt_ids//100,return_inverse=True)[1]
    angles=np.radians([10.,16.,22.,27.,32.,36.,39.,41.5])
    init=[]
    rng=np.random.default_rng(271828)
    for pos in origins:
        v=m.pos*.001-pos
        d=np.maximum(.0005,np.linalg.norm(v,axis=1));ray=v/d[:,None]
        flight=1000.*N_GROUP/C*d
        corrected=sel.time-flight[m.ix]
        clock=weighted_quantile(corrected,unexplained,[.45])[0]
        t=flight+clock
        vtime=np.exp(-.5*((corrected-clock)/2.)**2)*unexplained
        sampled,unused=sample_axes(ray[m.ix],vtime,modules,rng)
        bank=np.vstack([directions(),*axes,sampled])
        _,dr,_=sel.score(np.column_stack([field,np.zeros(len(mu))]),np.column_stack([times,t]))
        slope=np.clip(.35*dr[:,-1]-.65*grad,-1.,15.)
        exposure=projected_aperture((-np.einsum('ij,ij->i',m.normals,ray))[:,None])[:,0]/(d*d+.01)
        values,amp=scan(ray,exposure,slope,info,bank,np.cos(angles))
        candidates=[]
        for j in np.argsort(values.ravel())[::-1]:
            h,b=np.unravel_index(j,values.shape)
            if values[h,b]<=0.:break
            if any(bank[h]@a>.97 and abs(angles[b]-o)<.10 for a,o in candidates):continue
            candidates.append((bank[h],angles[b]))
            if len(candidates)>=3:break
        for ax,opening in candidates:
            polar=np.arccos(np.clip(ray@ax,-1.,1.))-opening
            width=np.radians(4.)
            raw=exposure*np.exp(-.5*(polar/width)**2)
            if raw.sum()<1.e-14:continue
            shape=raw/raw.sum()
            fisher=info@(shape*shape)
            amp=np.clip((slope@shape)/max(fisher,1.e-20),1.,.8*m.total)
            ll=m.obs.score(mu+amp*shape,m.ix)[0]
            joint=sel.score(np.column_stack([field,amp*shape]),np.column_stack([times,t]))[0].sum()
            value=.65*ll+.35*joint
            g=dict(vertices=[1000.*pos],axes=[ax],openings_deg=[np.degrees(opening)],widths_deg=[np.degrees(width)],lengths_mm=[0.])
            init.append((value,g,shape,amp,flight))
    return sorted(init,key=lambda value:-value[0])


def trial_seed(choice,t,mode,*,initial_clock=None):
    _,geom,shape,amplitude,flight=mode
    base=t['_template'];field=t['_rates'];c=field.shape[1]
    core=(*t.get('_kept',base.core_groups),(c,))
    candidate=replace(base,label='residual_cone_'+t['label'],shapes=np.vstack([base.shapes,shape]),
                center=np.column_stack([base.center,flight]),amplitudes=np.r_[field.sum(0),amplitude],
                intensity_groups=np.r_[base.intensity_groups,1+max(base.intensity_groups)],
                time_groups=np.r_[base.time_groups,len(t['clocks'])].astype(int),core_groups=core,dimensions=base.dimensions+8)
    clocks = None if initial_clock is None else np.r_[t['clocks'], initial_clock]
    out=choice.fit(candidate,iterations=18,initial_clocks=clocks)
    if out is None:return None
    for name in ('_transport','_hard_dimension','scattering_cost','_base_sections'):
        if name in t:out[name]=t[name]
    return out,c,(geom,0)


def compare(choice,records,optics):
    from finite_daughter import seeds,geometry_fit
    from photon_partition import photon_numbers
    from detached_conversion import residual_vertices
    from branch_emission import activated_states
    from staged_physics.primary import Aperture
    from wctering.likelihood.geometry import NORMALS,UPPER
    best={};conversions={}
    for r in records:
        if '_template' not in r or r['count']>2:continue
        k=r['count'];s=point(r,choice.event)
        if k not in best or s>best[k][0]:best[k]=s,r
        if '_conversion_spot' in r and (k not in conversions or s>conversions[k][0]):conversions[k]=s,r
    results=[];pe=photon_numbers(choice.model.q)
    axes=[np.asarray(g['axes']) for g,_ in optics.values()]
    # Compare the leading one- and two-ring histories, including the base of
    # a soft-electron fit so a charged hadron can challenge that interpretation.
    for k,(score,leader) in best.items():
        if k==0 and len(pe)>9*choice.minimum:continue
        trial=conversions[k][1]['_conversion_base'] if k in conversions else leader
        residual=trial['fractions']['prompt'][:,0]
        if residual@pe<choice.minimum:continue
        points=[]
        if k in conversions:points.append(conversions[k][1]['_conversion_spot']['position'])
        if '_transport' in trial:
            points.extend(v[0] for v in activated_states(trial))
        points.append(np.array([0.,0.,Aperture().z]))
        points.extend(residual_vertices(choice.event,residual,count=2))
        if k+1 in optics:points.extend(np.asarray(optics[k+1][0]['vertices'])*.001)
        chosen=[]
        for o in points:
            if np.min(UPPER-NORMALS@o)<-.002 or any(np.linalg.norm(o-v)<.10 for v in chosen):continue
            chosen.append(o)
        proposals=modes(choice,trial,chosen,axes)
        starts=[]
        for h in proposals[:2]:
            candidate=trial_seed(choice,trial,h)
            if candidate is None:continue
            fitted,c,g=candidate
            for ll,sp,x,stop in seeds(choice,fitted,c,g):
                starts.append((ll,sp,x,stop,fitted,c))
        seen=set()
        for ll,sp,x,stop,fitted,c in sorted(starts,key=lambda r:-r[0]):
            if sp in seen:continue
            seen.add(sp)
            candidate=geometry_fit(choice,fitted,c,sp,x,stop)
            if candidate is not None:results.append(candidate)
    return results
