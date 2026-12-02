"""Recover the observable electron core of a spatially unbound, calibrated light ridge."""
from functools import lru_cache
import numpy as np
from scipy.special import roots_legendre


@lru_cache(maxsize=1)
def energy_yield():
    from cascade_visible_light import material_table
    e,co,light,_=material_table()
    angular=light.mean(axis=0)
    # The factor of 2*pi cancels against the integral of the measured, axially
    # symmetric optical shape. Absolute units come from the same PMT calibration.
    y=np.trapz(angular,co,axis=-1)
    return e,y[:,0],y.sum(axis=1)


@lru_cache(maxsize=1)
def quadrature():
    return roots_legendre(32)


def sensitivity(model,geometry,index):
    from wctering.receiver.finite_source import raw
    from wctering.receiver.buffered import point_integrate
    point=np.asarray(geometry['vertices'][index])*1.e-3
    axis=np.asarray(geometry['axes'][index])
    opening=np.radians(geometry['openings_deg'][index])
    width=np.radians(geometry['widths_deg'][index])
    lengths=geometry.get('lengths_mm')
    span=0. if lengths is None else (lengths[index] or 0.)*.001
    x=np.r_[point,axis,span,opening,np.log(width)]
    if span<=.0001:
        mass=point_integrate(model.pos,model.normals,x,np.zeros(1),np.ones(1))[0]
    else:
        mass=raw(model.pos,model.normals,x,16)[0]
    node,weight=quadrature()
    lo=max(0.,opening-10.*width);hi=min(np.pi,opening+10.*width)
    angle=.5*(lo+hi+(hi-lo)*node)
    norm=.5*(hi-lo)*np.sum(weight*np.sin(angle)*np.exp(-.5*((angle-opening)/width)**2))
    return model.response*float(mass.sum())/max(1.e-20,norm),float(span)


def assign(choice,t,calibration):
    from prompt_ownership import ownership
    from module_supported_ring import lower_bound
    from material import material
    temp=t.get('_template')
    if temp is None or not t['count']:return t
    groups=t.get('_kept',temp.core_groups)
    if len(groups)!=t['count']:raise ValueError('Mismatch between visible columns and source groups')
    maps=[]
    for i,g in enumerate(groups):
        if len(g)==1:
            column=g[0]
        elif g in t.get('_reflected_parents',{}):
            column=t['_reflected_parents'][g]
        else:
            continue
        spec=calibration.get(temp.shapes[column].tobytes())
        if spec is not None:maps.append((i,column,spec))
    if not maps:return t
    energy,core,total=energy_yield()
    model=choice.model
    tbase=temp.center+np.asarray(t['clocks'])[temp.time_groups]
    rates=t['_rates'][model.ix].copy()
    times=tbase[model.ix].copy()
    fractions=np.ones(len(groups))
    diagnostics=[]
    water=material('electron')
    for i,c,(acceptance,length) in maps:
        aim=t['ring_amplitudes'][c]/max(acceptance,1.e-30)
        e=float(np.interp(aim,total,energy))
        # Above the tabulated span extrapolate the small below-margin tail
        # conservatively with the terminal ratio of uncounted light.
        fraction=float(np.interp(e,energy,core)/np.interp(e,energy,total))
        fractions[i]=fraction
        for column in groups[i]:
            full=rates[:,column].copy()
            rates[:,column]=full*fraction
            rates=np.column_stack([rates,(1.-fraction)*full])
            times=np.column_stack([times,times[:,column-1]])
        diagnostics.append(dict(group=i,kinetic_energy=e,core_share=fraction,length_mm=1000.*length,electron_range_mm=float(water['range_at'](e))))
    masks=np.array([sum(1<<j for j in g) for g in groups],np.int64)
    _,present=ownership(choice.selection.time,choice.selection.gate,rates,times,choice.selection.width[model.ix],
                       model.obs.offsets,model.obs.coefficients,masks)
    keep=np.flatnonzero(present.sum(axis=0)>=choice.minimum)
    regions=[]
    for j in keep:
        v=dict(t['neighborhoods'][j]);v.update({'gate_'+k:value for k,value in lower_bound(choice.event.pmt_ids,present[:,j]).items()})
        regions.append(v)
    part={}
    for name,before in t['fractions'].items():
        share=(before[:,1:]*fractions)[:,keep]
        part[name]=np.column_stack([1.-share.sum(1),share])
    return dict(t,label='calorimetric_'+t['label'],count=len(keep),fractions=part,neighborhoods=regions,
                ridge_energies=diagnostics,_kept=tuple(groups[j] for j in keep))
