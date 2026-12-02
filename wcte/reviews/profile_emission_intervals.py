"""Resolve the emission-time distribution of one fitted finite charged path."""

from dataclasses import replace

import numpy as np


def interval_fields(positions,normals,path,particle,parts=3,order=8):
    from material import material
    from physical_pulse import flight_integral
    from source import angular_rule,material_panels,moment_table,rule,states,trajectory
    from timed_charged_light import projected_aperture
    from wctering.seeding.coherent_timing import C,N_GROUP

    water=material(particle)
    total=1000.*path[9]
    traveled=total*path[10]
    boundary=np.clip((total-water['margin_mm'])/traveled,0.,1.)
    coarse=np.r_[np.linspace(0.,boundary,parts+1),np.linspace(boundary,1.,parts+1)[1:]]
    edges=np.unique(np.r_[material_panels(path,boundary,water),coarse])
    u,w=rule(order)
    weights=(np.diff(edges)[:,None]*w).ravel()
    arc=(edges[:-1,None]+np.diff(edges)[:,None]*u).ravel()
    loc,axis,_,_=trajectory(path,arc)
    steps=states(path,arc,water['distance'],water['energy_at'].c,water['scatter_at'].c,
                 *angular_rule(),False,water['mass'],water['index'],*moment_table(),water['margin_mm'])
    displacements=positions[:,None]-loc
    distance=np.maximum(np.linalg.norm(displacements,axis=2),1.e-9)
    ray=displacements/distance[:,:,None]
    cosines=np.clip(np.einsum('ijk,jk->ij',ray,axis),-1.,1.)
    incidence=-np.einsum('ijk,ik->ij',ray,normals)
    angular=np.exp(-.5*(np.arccos(cosines)-steps[:,0])**2/steps[:,6])
    light=(traveled*weights*steps[:,1])*angular*projected_aperture(incidence)/(distance**2+10000.)
    clock=flight_integral(particle)
    arrival=(clock(total)-clock(np.maximum(0.,total-traveled*arc)))/C+N_GROUP*distance/C
    sums=[];centers=[]
    for lo,hi in zip(coarse[:-1],coarse[1:],strict=True):
        interval=(arc>=lo)&(arc<hi)
        w=light[:,interval]
        mass=w.sum(1)
        t=np.divide((w*arrival[:,interval]).sum(1),mass,out=np.zeros(len(mass)),where=mass>1.e-30)
        sums.append(mass);centers.append(t)
    return np.asarray(sums).T,np.asarray(centers).T


def rebuild(choice,row, *, direct):
    from matched_light_fields import counted

    path=direct.get('daughter_path')
    particle=direct.get('daughter_particle')
    if path is None or particle is None:
        return None
    t=row['_template']
    core=next((j for j,(_,p,_) in direct.get('_ridge_paths',{}).items() if np.array_equal(path,p)),None)
    if core is None:
        return None
    group_counted=next((g for g in counted(row) if core in g),None)
    if group_counted is None:
        return None
    st=direct['_template']
    paired=np.flatnonzero(st.intensity_groups==st.intensity_groups[core])
    if len(paired)!=2 or paired[0]!=core:
        return None
    tail=int(paired[1])
    rate,clock=interval_fields(choice.model.pos,choice.model.normals,path,particle)
    for k,j in enumerate((core,tail)):
        index=slice(3*k,3*(k+1))
        block=rate[:,index]
        total=block.sum(1)
        means=clock[:,index]
        focal=t.center[:,j-1]
        no_light=total<=1.e-30
        means[no_light]=focal[no_light,None]
        block[no_light]=1.
        rate[:,index]=row['_rates'][:,j,None]*block/block.sum(1)[:,None]
    original=np.arange(len(t.amplitudes))
    kept=np.setdiff1d(original,paired)
    if len(kept)+rate.shape[1]>=63:
        return None
    col={int(j):int(k) for k,j in enumerate(kept)}
    new=t.core_groups if '_kept' not in row else row['_kept']
    groups=[]
    added=tuple(range(len(kept),len(kept)+3))
    for group in new:
        g=tuple(col[j] for j in group if j in col)
        if core in group:
            g+=added
        if not g:
            return None
        groups.append(g)
    strength=rate.sum(0)
    group_time=np.r_[t.time_groups[kept[1:]-1],np.repeat(t.time_groups[paired-1],3)]
    group_intensity=np.r_[t.intensity_groups[kept],np.repeat(t.intensity_groups[core],6)]
    template=replace(t,label='resolved_electron_emission_'+row['label'],
                     shapes=np.vstack([t.shapes[kept],(rate/np.maximum(1.e-30,strength)).T]),
                     center=np.column_stack([t.center[:,kept[1:]-1],clock]),
                     amplitudes=np.r_[row['_rates'][:,kept].sum(0),strength],
                     time_groups=group_time,intensity_groups=group_intensity,core_groups=tuple(groups))
    fit=choice.fit(template,iterations=24,initial_clocks=row['clocks'])
    if fit is None or fit['count']!=row['count']:
        return None
    fit.update(_kept=tuple(groups),daughter_path=path,daughter_particle=particle,
               scattering_cost=row.get('scattering_cost',0.))
    return fit
