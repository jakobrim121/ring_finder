"""Challenge concentrated unassigned prompt light with finite single- and two-site showers."""
from functools import lru_cache

import numpy as np

from joint_shower_sources import compare_configuration, fit_centers
from photon_partition import photon_numbers
from ridge_cascade import omit
from simultaneous_turns import point


@lru_cache(maxsize=2)
def module_neighborhoods(ids_blob, positions_blob):
    ids=np.frombuffer(ids_blob,dtype=np.int64)
    xyz=np.frombuffer(positions_blob,dtype=np.float64).reshape(-1,3)*.001
    _,group=np.unique(ids//100,return_inverse=True)
    centers=np.stack([np.bincount(group,weights=xyz[:,j])/np.bincount(group) for j in range(3)],axis=1)
    distances=np.linalg.norm(centers[:,None]-centers[None],axis=2)
    spacing=np.median(np.min(np.where(distances>0.,distances,np.inf),axis=1))
    # Four physical resolutions cover a single multi-PMT module through a
    # broad patch on either wall. The normalization accounts for edge modules.
    scales=spacing*np.array([.60,1.10,1.85,3.])
    kernels=np.exp(-.5*(distances[None]/scales[:,None,None])**2)
    return group,kernels.reshape(-1,len(centers)),centers


def patches(choice,trial):
    m=choice.model;field=trial['_rates'];t=trial['_template']
    group,filters,_=module_neighborhoods(np.ascontiguousarray(m.active,dtype=np.int64).tobytes(),
                                          np.ascontiguousarray(m.pos,dtype=np.float64).tobytes())
    predicted=np.clip(trial['fractions']['prompt'][:,0],0.,1.)
    n=photon_numbers(m.q)
    amount=n*predicted
    support=-np.expm1(n*np.log1p(-np.minimum(predicted,1.-1.e-14)))
    if support.sum()<choice.minimum:return []
    count=np.bincount(group[m.ix],weights=amount,minlength=len(filters[0]))
    groups=trial.get('_kept',t.core_groups)
    counted={c for g in groups for c in g}
    other=sorted(set(range(field.shape[1]))-counted)
    null=field[:,other].sum(1)
    null=np.bincount(group,weights=null,minlength=len(count))
    null/=max(1.e-20,null.sum())
    mean=filters@null
    data=filters@count
    expected=amount.sum()*mean
    variance=amount.sum()*np.maximum(0.,(filters**2)@null-mean**2)
    score=(data-expected)/np.sqrt(np.maximum(1.,variance))
    occupied=filters[:,group[m.ix]]@support
    score[occupied<choice.minimum]=-np.inf
    if not np.any(np.isfinite(score)):return []
    found=[]
    for i in np.argsort(-score):
        if not np.isfinite(score[i]):break
        h=filters[i,group[m.ix]]
        if any((h*prev)@amount>.55*min(h@amount,prev@amount) for prev,_ in found):
            continue
        found.append((h,float(score[i])))
        if len(found)==2:break
    return [(h,predicted*h,z,group,filters) for h,z in found]


def vertex(choice,parent,mask,share,origins):
    from conversion_light import fit_spot
    from conversion_cascade_fit import spectrum
    from detached_conversion import residual_vertices
    from wctering.likelihood.geometry import NORMALS,UPPER
    m=choice.model
    region=residual_vertices(choice.event,share,count=3)
    pe=photon_numbers(m.q)
    w=share*pe
    if w.sum()<choice.minimum:return None
    # A broad cluster does not require a thin annulus as a seed. Near-wall
    # conversion sites also produce a measurable pattern inside a single mPMT.
    domes=m.pos[m.ix]*.001
    center=np.average(domes,axis=0,weights=w)
    normal=np.average(m.normals[m.ix],axis=0,weights=w);normal/=max(1.e-12,np.linalg.norm(normal))
    region.extend(center+d*normal for d in (.10,.28,.55,.95))
    region.extend(origins)
    region=[r for r in region if np.min(UPPER-NORMALS@r)>=-.006]
    es,co,density,*_=spectrum()
    fitted=fit_spot(choice,parent,share,region,minimum=1.01,maximum=es[-1],
                    spectrum=(es,co,np.ascontiguousarray(density.sum(0))))
    if fitted is None:return None
    return (-1,fitted['position'],fitted['axis'],fitted['energy'],fitted['clock'])


def compare(choice,records,optics):
    tagged=[r for r in records if r.get('count',0)>0 and '_template' in r]
    if not tagged:return []
    leading=max(tagged,key=lambda r:point(r,choice.event))
    patches_found=patches(choice,leading)
    if not patches_found:return []
    t=leading['_template'];field=leading['_rates'];m=choice.model
    checked=leading.get('_kept',t.core_groups)
    counted={c for g in checked for c in g}
    # Keep counted tracks together with all tails that share their calibrated
    # gain or clock. An independently fitted, wholly uncounted source can be
    # refit at the cluster location instead of adding its photons twice.
    removable=[]
    amplitude_groups=t.intensity_groups
    for a in set(amplitude_groups[1:]):
        cols=np.flatnonzero(amplitude_groups==a)
        if 0 in cols or any(c in counted for c in cols):
            continue
        clocks=set(t.time_groups[cols-1])
        if any(k in clocks for i,k in enumerate(t.time_groups,start=1) if i not in cols):
            continue
        removable.append(cols)
    origins=[]
    for g,_ in optics.values():
        origins.extend(np.asarray(g['vertices'])*.001)
    extra=[]
    for projected,share,significance,_,_ in patches_found:
        # With no concentration of unassigned light, the existing uncounted
        # source can still be challenged at its own physically fitted site.
        if significance<1. and not removable:continue
        measures=[]
        for cols in removable:
            profile=field[m.ix][:,cols].sum(1)
            if profile.sum()>1.:
                measures.append((float(projected@profile/profile.sum()),cols))
        drop=max(measures,key=lambda r:r[0])[1] if measures and max(q for q,c in measures)>.5 else np.zeros(0,int)
        old=omit(leading,drop,6) if len(drop) else dict(leading,_kept=tuple(checked),scattering_cost=leading.get('scattering_cost',0.))
        start=vertex(choice,old,projected,share,origins)
        if start is not None:
            extra.append((drop,start))
    out=[]
    cases=[([d],[s]) for d,s in extra]
    if len(extra)>1:
        d=[q for q,_ in extra];s=[p for _,p in extra]
        if np.linalg.norm(s[0][1]-s[1][1])>.08 or s[0][2]@s[1][2]<.96:
            cases.append((d,s))
    for omit_groups,spots in cases:
        columns=sorted({int(c) for g in omit_groups for c in g})
        removed=len({tuple(g) for g in omit_groups if len(g)})
        old=omit(leading,columns,6*removed) if columns else dict(leading,_kept=tuple(checked),scattering_cost=leading.get('scattering_cost',0.))
        result=fit_centers(choice,old,spots,independent=True)
        if result is not None:
            out.extend(compare_configuration(choice,*result))
    return out
