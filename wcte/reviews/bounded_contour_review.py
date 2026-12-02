"""Compare weak reflected contours with physically bounded electron light."""

from dataclasses import replace
from functools import lru_cache

import numpy as np

from matched_light_fields import block,counted
from simultaneous_turns import point


@lru_cache(maxsize=2)
def angular_table(scale):
    """Vary the angular dispersion while conserving each transport yield."""
    from conversion_light import photon_table
    from material import material

    water=material('electron')
    energies,cosines,ordinary=photon_table()
    angles=np.arccos(cosines)
    density=np.empty_like(ordinary)
    for i,(energy,profile) in enumerate(zip(energies,ordinary,strict=True)):
        beta=np.sqrt(max(0.,1.-(1.+energy/water['mass'])**-2))
        cone=np.arccos(np.clip(1./max(1.e-20,water['index']*beta),0.,1.))
        angle=cone+(angles-cone)/scale
        shaped=np.interp(np.cos(np.clip(angle,0.,np.pi)),cosines,profile)
        shaped[(angle<0.)|(angle>np.pi)]=0.
        density[i]=shaped*np.trapz(profile,cosines)/max(1.e-30,np.trapz(shaped,cosines))
    return energies,cosines,np.ascontiguousarray(density)


def sites(choice, lead, ring, light):
    from module_point_vertices import measure
    from shared_residual_ring import direct_geometry

    available,_=direct_geometry(lead,counted(lead))
    points=[]
    if ring in available:
        _,p=available[ring]
        points.extend(p[:3]+f*p[9]*p[10]*p[3:6] for f in (.12,.46,.79))
    measured=measure(choice.event,light)
    if measured is not None:
        vertices,timing,angular,_=measured
        for fraction in (0.,.5,1.):
            for center in vertices[np.argsort(-(timing+fraction*angular))[:4]]:
                if all(np.linalg.norm(center-p)>.14 for p in points):
                    points.append(center)
    strong=choice.q*light>=.5
    if np.count_nonzero(strong)>=4:
        p=.001*np.average(choice.event.pmt_positions_mm[strong],axis=0,weights=(choice.q*light)[strong])
        n=p/max(.12,np.linalg.norm(p))
        points.extend(p-distance*n for distance in (.14,.28,.46))
    return points


def alternatives(choice, lead, ring, contour):
    from conversion_light import attach,fit_spot,point_seeds
    from material import material
    from ridge_cascade import omit

    cores=counted(lead)
    item=block(lead,cores[ring])
    columns,dim=(cores[ring],6) if item is None else (item.columns,item.dimensions)
    if not len(columns) or any(c in cores[1-ring] for c in columns):
        return
    lower=omit(lead,columns,dim)
    if lower['count']!=1:
        return
    t=lower['_template']
    centers=t.center+lower['clocks'][t.time_groups]
    water=material('electron')
    ceiling=float(water['energy_at'](.5*water['margin_mm']))
    points=sites(choice,lead,ring,contour)
    initial=point_seeds(choice,contour,lower['_rates'],centers,points)
    for i,(_,start,axis,_) in enumerate(initial[:4]):
        base=np.exp(start[5])
        starts=[(1.,base)]
        if i<3:
            starts.extend((scale,base) for scale in (.5,.72))
        for scale,e in starts:
            table=None if scale==1. else angular_table(scale)
            spot=fit_spot(choice,lower,contour,points,maximum=ceiling,spectrum=table,
                          start=dict(position=start[:3],axis=axis,energy=e,clock=start[6]))
            if spot is None:
                continue
            row=attach(choice,lower,spot)
            if row is not None and row['count']==1:
                if table is not None:
                    # The angular dispersion is an additional coordinate.
                    template=row['_template']
                    row.update(dimension=row['dimension']+1,
                               _template=replace(template,dimensions=template.dimensions+1))
                yield row


def compare(choice, rows):
    from calibrated_receiver_review import interleaving,profile
    from receiver_dispersion import rescore
    from retained_section_lepton import pulse_share
    from within_module_pattern import measure

    event=choice.event
    lead=max(rows,key=lambda row:point(row,event))
    if (lead['count']!=2 or not lead['label'].startswith('wall_return_') or lead.get('_transport') is not None
            or lead.get('visible_charge_credit') or lead.get('resolved_ring_credit') or lead.get('electron_turn_posterior')):
        return []
    scores=[point(row,event) for row in rows if row['count']==1]
    base=point(lead,event)
    if not scores or base-max(scores)>2.*np.log(max(2,len(choice.q))):
        return []
    before=lead['fractions']['prompt'][:,1:]
    mass=choice.q@before
    weak=int(mass.argmin())
    if mass[weak]<choice.minimum or mass[1-weak]<3.*mass[weak]:
        return []
    # A distinct optical contour can still come from a short electron below the counting range.
    contour=before[:,weak]
    options=[]
    for row in rescore(choice,list(alternatives(choice,lead,weak,contour))):
        gain=point(row,event)-base
        if gain<=np.log(2.):
            continue
        after=row['fractions']['prompt'][:,1]
        if choice.q@np.minimum(after,before[:,1-weak]) < .98*mass[1-weak]:
            continue
        predicted=pulse_share(choice,row,row['_rates'].shape[1]-1)
        overlap=choice.q@np.minimum(contour,predicted)
        if overlap < choice.minimum or 2.*overlap < .65*(choice.q@(contour+predicted)):
            continue
        charge=(row['charge_by_module']-lead['charge_by_module']).sum()
        joint=(row['joint_by_module']-lead['joint_by_module']).sum()
        if joint>charge>0.:
            options.append((gain,row))
    if not options:
        return []
    model=choice.model
    layouts=(interleaving(model),(model.active//100+model.active%100)%2)
    transfer=profile(choice,lead,layouts)
    pattern=measure(choice,lead)
    if pattern is None:
        return []
    for gain,row in sorted(options,key=lambda item:-item[0])[:2]:
        if min(profile(choice,row,layouts)-transfer+gain)<=np.log(2.):
            continue
        own=measure(choice,row)
        if own is None:
            continue
        dcharge,djoint=np.subtract(own,pattern)
        timing=djoint-dcharge
        contrast=2.*(dcharge+choice.time_weight*timing)
        if timing.sum()>0. and contrast.sum()>contrast.max(initial=0.):
            return [dict(row,label='bounded_electron_contour_'+row['label'])]
    return []
