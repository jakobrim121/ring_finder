"""Development search for alternatives outside the normal geometry budget."""

from functools import lru_cache

import numpy as np

from finite_daughter import geometry_fit,seeds
from module_point_vertices import nominate as module_vertices
from photon_partition import photon_numbers
from residual_charged_track import trial_seed
from ridge_cascade import omit
from simultaneous_turns import point
from terminal_residual import shortlist,vertices


@lru_cache(maxsize=1)
def directions():
    count=1152
    j=np.arange(count)+.5
    z=1.-2.*j/count
    phi=np.pi*(3.-np.sqrt(5.))*j
    r=np.sqrt(1.-z*z)
    return np.column_stack([r*np.cos(phi),r*np.sin(phi),z])


def references(choice, lead):
    yield lead
    if lead['count']==0:
        return
    t=lead['_template']
    kept=lead.get('_kept',t.core_groups)
    claimed={i for group in kept for i in group}
    candidates=[]
    for g in t.limits:
        cols=np.flatnonzero(t.intensity_groups==g)
        if len(cols)==0 or 0 in cols or set(cols)&claimed:
            continue
        phase=np.unique(t.time_groups[cols-1])
        if len(phase)==1 and np.array_equal(cols,1+np.flatnonzero(t.time_groups==phase[0])):
            strength=lead['_rates'][choice.model.ix][:,cols].sum()
            candidates.append((strength,cols))
    for amount,cols in sorted(candidates,key=lambda v:-v[0])[:2]:
        if amount<choice.minimum/3.:
            break
        sub=omit(lead,cols,6)
        base=choice.fit(sub['_template'],iterations=21)
        if base is None or base['count']!=lead['count']:
            continue
        if any(g['gate_pmt_support']<choice.minimum for g in base['neighborhoods']):
            continue
        for name in ('_kept','_transport','_hard_dimension','_electron_paths','scattering_cost'):
            if name in sub:
                base[name]=sub[name]
        yield base


def positions(choice, lead, base, records, optics, beam):
    from source import trajectory
    from wctering.likelihood.geometry import NORMALS,UPPER

    fraction=base['fractions']['prompt'][:,0]
    initial=vertices(choice,records,base,optics,fraction)
    initial.extend((p,None) for p in module_vertices(choice.event,fraction,count=3,angular_weight=.5))
    if beam is not None and beam[0] is not None:
        path=np.asarray(beam[1]['parameters'])[:12]
        p=trajectory(path,np.array([.45,.70,.86,1.,1.16]))[0]*.001
        initial.extend((z,None) for z in p)
    initial.extend((site[0],site[3]) for _,site in lead.get('_shower_sites',()))
    accepted=[]
    for p,t in initial:
        if np.min(UPPER-NORMALS@p)>-.002 and all(np.linalg.norm(p-o)>.075 for o,_ in accepted):
            accepted.append((p,t))
    return accepted[:14]


def compare(choice, records, optics, beam):
    lead=max(records,key=lambda r:point(r,choice.event))
    if lead['count']>2:
        return []
    q=photon_numbers(choice.model.q)
    if q@lead['fractions']['prompt'][:,0]<choice.minimum:
        return []
    axes=np.vstack([directions(),*[np.asarray(geom['axes']) for geom,_ in optics.values()]])
    fits=[]
    for base in references(choice,lead):
        origins=positions(choice,lead,base,records,optics,beam)
        for mode in shortlist(choice,base,origins,axes,count=6,per_clock=3):
            trial=trial_seed(choice,base,mode)
            if trial is None:
                continue
            ready,column,geo=trial
            fits.extend((amount,species,path,stop,ready,column) for amount,species,path,stop in seeds(choice,ready,column,geo))
    tried={}
    out=[]
    for _,species,path,stop,ready,column in sorted(fits,key=lambda v:-v[0]):
        seen=tried.setdefault(species,[])
        if len(seen)>=2 or any(np.linalg.norm(path[:3]-p[:3])<.12 and path[3:6]@p[3:6]>.95 for p in seen):
            continue
        seen.append(path)
        trial=geometry_fit(choice,ready,column,species,path,stop)
        if trial is not None:
            trial['label']='wide_'+trial['label']
            out.append(trial)
    return out
