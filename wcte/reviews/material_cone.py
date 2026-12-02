"""Convert an optical ridge into a finite, energy-losing emitter with an absolute PE budget."""
from dataclasses import replace
import numpy as np


def paths_for_ridge(model, geometry, template, ring):
    from material import material
    from physical_pulse import wavefront
    from qualified_optical_tracks import paths_for_cone
    from residual_joint_optics import path_from_geometry
    from value_only_receiver import receiver_values

    try:
        cone=path_from_geometry(geometry,ring-1)
    except ValueError:
        return []
    omitted=template.amplitudes@template.shapes-template.amplitudes[ring]*template.shapes[ring]
    lower,upper=np.exp(model.bounds[-2])
    by_particle={}
    for particle,path in paths_for_cone(model,cone,template.amplitudes[ring]):
        distance=path[9]*path[10]*1000.
        light=distance*receiver_values(model.pos,model.normals,path,6,particle)
        if min(light[0].sum(),light.sum())<=1.e-12:
            continue
        field=light.sum(0)
        scale=np.clip(template.amplitudes[ring]/field.sum(),lower,upper)
        ll=model.obs.score(omitted+scale*field,model.ix)[0]
        if particle not in by_particle or ll>by_particle[particle][0]:
            by_particle[particle]=(ll,particle,path,light)
    result=[]
    for _,particle,path,light in sorted(by_particle.values(),key=lambda r:-r[0])[:2]:
        times,_,_=wavefront(model.pos,model.normals,path,particle,order=6)
        nominal=model.response*light
        amplitude=nominal.sum(1)
        shapes=nominal / np.maximum(amplitude[:,None],1.e-300)
        bounds=(float(lower/model.response*amplitude.sum()),float(upper/model.response*amplitude.sum()))
        result.append(dict(particle=particle,path=path,shape=shapes,time=times,amp=amplitude,bounds=bounds))
    return result


def replace_ridge(template,index,field):
    """Count the above-margin core and keep the slowing tail in the same pulse and clock."""
    n=len(template.amplitudes)
    flux=np.r_[template.amplitudes,field['amp'][1]]
    flux[index]=field['amp'][0]
    shape=np.vstack([template.shapes,field['shape'][1]])
    shape[index]=field['shape'][0]
    center=np.column_stack([template.center,field['time'][1]])
    center[:,index-1]=field['time'][0]
    intensity=np.arange(n) if template.intensity_groups is None else template.intensity_groups
    intensity=np.r_[intensity,intensity[index]]
    time=np.r_[template.time_groups,template.time_groups[index-1]]
    limits=dict(template.limits)
    limits[intensity[index]]=field['bounds']
    return replace(template,label=f'material_{template.label}_{field["particle"]}_{index}',shapes=shape,
                   center=center,amplitudes=flux,time_groups=time,intensity_groups=intensity,limits=limits)


def physical_variants(choice,template,fields):
    # The banks are small. Replace every independent ridge, profiling all
    # source yields against the same measured charge before fitting its clock.
    # Keep candidates with distinct threshold counts through the expensive fit.
    from itertools import product
    groups=[(g[0],fields[template.shapes[g[0]].tobytes()]) for g in template.core_groups
            if len(g)==1 and fields.get(template.shapes[g[0]].tobytes())]
    if not groups:
        return []
    from scipy.optimize import minimize
    hypotheses={}
    for options in product(*(f for _,f in groups)):
        candidate=template
        for (column,_),option in zip(groups,options,strict=True):
            candidate=replace_ridge(candidate,column,option)
        m=choice.model
        ag=candidate.intensity_groups
        weights=np.bincount(ag,weights=candidate.amplitudes)
        ratio=candidate.amplitudes/np.maximum(weights[ag],1.e-20)
        basis=np.zeros((len(weights),len(m.pos)))
        np.add.at(basis,ag,ratio[:,None]*candidate.shapes)
        bounds=[(1.e-9,1.e4)]*len(weights)
        for j,v in candidate.limits.items():
            lo,hi=(0.,v) if np.isscalar(v) else v
            bounds[j]=(max(0.,lo/m.total),hi/m.total)
        def objective(y):
            ll,neg=m.obs.score((y*m.total)@basis,m.ix)
            return -ll/m.total,basis@neg
        opt=minimize(objective,weights/m.total,method='L-BFGS-B',jac=True,bounds=bounds,
                     options=dict(maxiter=16,gtol=1.e-6,ftol=1.e-9))
        amp=opt.x[ag]*m.total*ratio
        mean=amp@candidate.shapes
        means=mean[m.ix]
        prim=[(amp[list(g)]@candidate.shapes[list(g)])[m.ix] for g in candidate.core_groups]
        k=sum((1-m.obs.no_source(means,np.clip(s/np.maximum(means,1.e-20),0.,1.))).sum() >= choice.minimum for s in prim)
        if k not in hypotheses or -opt.fun>hypotheses[k][0]:
            hypotheses[k]=(-opt.fun,replace(candidate,amplitudes=amp),options)
    out=[]
    for _,hyp,options in hypotheses.values():
        result=choice.fit(hyp,iterations=22)
        if result is None:
            continue
        keep=[i for i,row in enumerate(result['neighborhoods']) if row['gate_pmt_support']>=choice.minimum]
        result['count']=len(keep)
        result['neighborhoods']=[result['neighborhoods'][j] for j in keep]
        for label,shares in result['fractions'].items():
            signal=shares[:,1+np.asarray(keep,dtype=int)]
            result['fractions'][label]=np.column_stack([1.-signal.sum(1),signal])
        result['_kept']=tuple(hyp.core_groups[j] for j in keep)
        result['_ridge_paths']={c:(opt['particle'],opt['path'],8) for (c,_),opt in zip(groups,options)}
        result['daughter_energies']=[float(material_energy(o)) for o in options]
        result['_electron_paths']=[((c,),opt['path']) for (c,_),opt in zip(groups,options) if opt['particle']=='electron']
        out.append(result)
    return out


def material_energy(option):
    from material import material
    return material(option['particle'])['energy_at'](1000.*option['path'][9])
