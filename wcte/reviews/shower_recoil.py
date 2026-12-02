"""Compare a shower's timing and charge against a finite charged recoil."""

from dataclasses import replace

import numpy as np

from charge_starts import weighted_quantile
from finite_daughter import geometry_fit, seeds
from photon_partition import photon_numbers
from ridge_cascade import omit
from simultaneous_turns import point


def collapse(choice, trial, columns, site):
    old=omit(trial,columns,6)
    t=old['_template']
    model=choice.model
    pos,axis,_,clock=site
    combined=trial['_rates'][:,columns]
    total=combined.sum(1)
    pe=photon_numbers(model.q)
    share=total[model.ix]/np.maximum(trial['_rates'][model.ix].sum(1),1.e-20)
    support=-np.expm1(pe*np.log1p(-np.minimum(share,1.-1.e-14))).sum()
    if support<choice.minimum or total.sum()<1.:
        return None
    source=trial['_template']
    abs_time=source.center+np.asarray(trial['clocks'])[source.time_groups]
    times=np.divide((combined*abs_time[:,columns-1]).sum(1),total,
                    out=np.full(len(total),clock),where=total>1.e-25)
    c=len(t.amplitudes)
    strength=total.sum()
    new=replace(t,label='shower_recoil_site',shapes=np.vstack([t.shapes,total/strength]),
                amplitudes=np.r_[t.amplitudes,strength],center=np.column_stack([t.center,times-clock]),
                core_groups=(*old['_kept'],(c,)),intensity_groups=np.r_[t.intensity_groups,1+t.intensity_groups.max()],
                time_groups=np.r_[t.time_groups,len(old['clocks'])],dimensions=t.dimensions+8)
    ready=dict(old,_template=new,_rates=np.column_stack([old['_rates'],total]),_kept=new.core_groups,
               ring_amplitudes=new.amplitudes,clocks=np.r_[old['clocks'],clock],label='shower_recoil_site')
    dr=model.pos[model.ix]*.001-pos
    ray=dr/np.maximum(np.linalg.norm(dr,axis=1)[:,None],1.e-10)
    opening=np.degrees(np.arccos(np.clip(ray@axis,-1.,1.)))
    spread=weighted_quantile(opening,pe*share,[.25,.50,.75])
    angle=np.clip(spread[1],13.,42.)
    widths=float(np.clip(.5*(spread[2]-spread[0]),2.,9.))
    geometries=[dict(vertices=[1000.*pos],axes=[axis],openings_deg=[v],widths_deg=[widths],lengths_mm=[0.])
                for v in np.unique(np.clip([angle-5.,angle+2.],12.,42.))]
    return ready,c,geometries,float(support)


def compare(choice, records):
    eligible={}
    for t in records:
        k=t['count']
        if k not in (1,2) or not t.get('_shower_sites'):
            continue
        score=point(t,choice.event)
        if k not in eligible or score>eligible[k][0]:
            eligible[k]=(score,t)
    results=[]
    for score,t in eligible.values():
        used={column for g in t['_kept'] for column in g}
        sites=[]
        for columns,site in t['_shower_sites']:
            if len(columns)==0:
                continue
            candidate=collapse(choice,t,columns,site)
            if candidate is not None:
                # Prefer a concentrated source currently assigned to background.
                sites.append((any(j in used for j in columns),-candidate[-1],candidate))
        if not sites:
            continue
        ready,c,geometry,_=min(sites,key=lambda r:r[:2])[-1]
        starts=[r for g in geometry for r in seeds(choice,ready,c,(g,0),particles=('pion','proton'))]
        seen=set()
        for _,particle,path,stops in sorted(starts,key=lambda r:-r[0]):
            if particle in seen:
                continue
            seen.add(particle)
            fit=geometry_fit(choice,ready,c,particle,path,stops)
            if fit is not None:
                results.append(fit)
    return results
