"""One Lambertian reflection of an event's predicted light at the instrumented wall."""
from dataclasses import replace
from functools import lru_cache
import numpy as np
from numba import njit
from lookup import cap
from simultaneous_turns import point

@njit(cache=True)
def transfer(pos,normal,modules,sites,faces,speed):
    nm=len(sites);n=len(pos)
    weight=np.zeros((nm,n));distance=np.zeros_like(weight)
    for a in range(nm):
        for i in range(n):
            if a==modules[i]:continue
            vec=pos[i]-sites[a]
            length=np.sqrt(vec@vec)
            if length<.02:continue
            ray=vec/length
            opening=max(0.,faces[a]@ray)
            collect=cap(-normal[i]@ray)[0]
            weight[a,i]=opening*collect/(length*length+.01)
            distance[a,i]=speed*length
        mass=weight[a].sum()
        if mass>0.:weight[a]/=mass
    return weight,weight*distance,weight*distance**2


@lru_cache(maxsize=1)
def survey():
    from wctering.likelihood.geometry import active_geometry
    from wctering.seeding.coherent_timing import C,N_GROUP
    ids,p,n=active_geometry()
    modules=np.unique(ids//100,return_inverse=True)[1]
    pos=p*.001
    sites=np.stack([pos[modules==i].mean(0) for i in range(1+modules.max())])
    face=np.stack([n[modules==i].mean(0) for i in range(len(sites))])
    face/=np.linalg.norm(face,axis=1)[:,None]
    return modules,transfer(pos,n,modules,sites,face,1000.*N_GROUP/C)


def returned(modules,kernel,rates,clocks,columns):
    # The wall illumination and its arrival times are supplied by the same
    # finite-track hypothesis. Group the incident flux at each surveyed mPMT.
    w,wt,wt2=kernel
    power=rates[:,columns]
    t=clocks[:,np.asarray(columns)-1]
    flux=np.bincount(modules,weights=power.sum(1))
    first=np.bincount(modules,weights=(t*power).sum(1))
    second=np.bincount(modules,weights=(t*t*power).sum(1))
    light=flux@w
    mean=(first@w+flux@wt)/np.maximum(light,1.e-30)
    variance=(second@w+2.*(first@wt)+flux@wt2)/np.maximum(light,1.e-30)-mean**2
    sigma=np.sqrt(np.maximum(variance,0.))
    return light,mean-sigma,mean+sigma


def extend(choice,trial,*,pending_groups=()):
    from threshold_light import fit_replacement
    base=trial['_template'];field=trial['_rates'];amps=field.sum(0)
    if len(amps)<2 or amps[1:].sum()<1.:return None
    modules,kernel=survey()
    if len(modules)!=len(field):return None
    times=base.center+np.asarray(trial['clocks'])[base.time_groups]
    groups=(*trial.get('_kept',base.core_groups),*pending_groups)
    other=sorted(set(range(1,len(amps)))-{j for g in groups for j in g})
    buckets=[*groups]
    if other:buckets.append(tuple(other))
    shapes=[];arrival=[];strength=[];dt=[]
    new_groups=list(groups);parents={}
    for h,cols in enumerate(buckets):
        light,tlow,thigh=returned(modules,kernel,field,times,list(cols))
        mass=light.sum()
        if mass<1.e-7:continue
        first=len(amps)+len(shapes)
        shape=light/mass
        strongest=cols[int(np.argmax(amps[list(cols)]))]
        timer=int(base.time_groups[strongest-1])
        shapes.extend([shape,shape]);strength.extend([.05*mass,.05*mass])
        arrival.extend([tlow-trial['clocks'][timer],thigh-trial['clocks'][timer]])
        dt.extend([timer,timer])
        if h<len(groups):
            new_groups[h]=(*cols,first,first+1)
            if len(cols)==1:parents[new_groups[h]]=cols[0]
    if not shapes:return None
    intensity_groups=base.intensity_groups
    new_amp=int(intensity_groups.max())+1
    # A single free return fraction is shared by every source. Unity is the
    # upper bound on the one-bounce relative yield in this transport model.
    limits=dict(base.limits);limits[new_amp]=(0.,10.*sum(strength))
    updated=replace(base,label='wall_return_'+trial['label'],shapes=np.vstack([base.shapes,*shapes]),
                    center=np.column_stack([base.center,*arrival]),amplitudes=np.r_[amps,strength],
                    time_groups=np.r_[base.time_groups,dt].astype(int),intensity_groups=np.r_[intensity_groups,np.full(len(shapes),new_amp)],
                    core_groups=tuple(new_groups) or ((1,),),dimensions=base.dimensions+1,limits=limits)
    out=fit_replacement(choice,updated,tuple(new_groups))
    if out is None:return None
    keep=[j for j,v in enumerate(out['neighborhoods']) if v['gate_pmt_support']>=choice.minimum]
    out['count']=len(keep);out['_kept']=tuple(new_groups[j] for j in keep)
    out['neighborhoods']=[out['neighborhoods'][j] for j in keep]
    for label,f in out['fractions'].items():
        g=f[:,1+np.asarray(keep,int)]
        out['fractions'][label]=np.column_stack([1.-g.sum(1),g])
    from observable_electron_turns import electron_fields
    from replace_prompt_pulse import direct_paths
    # A return from an electron-only group belongs to that same track. Record
    # its columns here so later column remappings preserve their ownership.
    out['_electron_paths'] = [
        (new_groups[i] if g == groups[i] else g, p)
        for i, g, p in electron_fields(trial)
    ]
    out['_wall_direct_geometry']={**trial.get('_wall_direct_geometry',{}), **direct_paths(trial)}
    if '_charged_track_columns' in trial:
        out['_charged_track_columns'] = trial['_charged_track_columns']
    if '_localized_recoil' in trial:
        out['_localized_recoil'] = trial['_localized_recoil']
    if '_photon_site' in trial:
        out['_photon_site'] = trial['_photon_site']
    if '_retained_branch' in trial:
        out['_retained_branch'] = trial['_retained_branch']
    out.update(_reflected_parents=parents,_wall_return_start=len(amps),
               wall_fraction=float(out['ring_amplitudes'][len(amps):].sum()/max(out['ring_amplitudes'][1:len(amps)].sum(),1.e-12)),
               scattering_cost=trial.get('scattering_cost',0.))
    return out


def compare(choice,trials):
    best={}
    for r in trials:
        if '_template' not in r:continue
        k=r['count'];s=point(r,choice.event)
        if k not in best or s>best[k][0]:best[k]=s,r
    return [v for _,r in best.values() if (v:=extend(choice,r)) is not None]
