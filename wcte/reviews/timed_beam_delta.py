"""Test whether prompt knock-on light and one incoming track explain a split."""

import math
from dataclasses import replace

import numpy as np
from numba import njit

from fast_knockon import angular
from lookup import cap as aperture_response


@njit(cache=True)
def integrate(positions,normals,points,axes,opening,weights,clock,path_length,opening_grid,polar_grid,coef,photon_speed):
    mass=np.zeros(len(positions))
    arrival=np.zeros(len(positions))
    for j,p in enumerate(points):
        angle=min(opening_grid[-1],max(opening_grid[0],opening[j]))
        cell=min(max(np.searchsorted(opening_grid,opening[j])-1,0),len(opening_grid)-2)
        x=angle-opening_grid[cell]
        light=weights[j]*path_length
        for i in range(len(positions)):
            dx,dy,dz=positions[i]-p
            distance=max(1.e-9,math.sqrt(dx*dx+dy*dy+dz*dz))
            rx,ry,rz=dx/distance,dy/distance,dz/distance
            cosine=min(1.,max(-1.,rx*axes[j,0]+ry*axes[j,1]+rz*axes[j,2]))
            density,_,_=angular(x,math.acos(cosine),polar_grid,coef[cell],True)
            acceptance=aperture_response(-rx*normals[i,0]-ry*normals[i,1]-rz*normals[i,2])[0]
            value=light*density*max(1.e-30,acceptance/(distance**2+10000.))
            mass[i]+=value
            arrival[i]+=value*(clock[j]+photon_speed*distance)
    return mass,arrival


def wave(model,path,particle,order):
    import analytic_knockon
    from material import material
    from physical_pulse import flight_integral
    from source import trajectory
    from wctering.seeding.coherent_timing import C,N_GROUP

    water=material(particle)
    path=analytic_knockon.bounded_path(path,water['maximum_range_mm'])
    nodes,weights=analytic_knockon.roots_legendre(order)
    u=.5*(nodes+1.)
    points,axes,_,_=trajectory(path,u)
    ran=1000.*path[9]
    travel=ran*path[10]
    remaining=ran-travel*u
    energy=water['energy_at'](remaining)
    beta=np.sqrt(1.-(1.+energy/water['mass'])**-2)
    offset=np.arccos(np.clip(1./(water['index']*beta),-1.,1.))
    flight=flight_integral(particle)
    clock=(flight(ran)-flight(remaining))/C
    table=analytic_knockon.table()
    rate,when=integrate(model.pos,model.normals,points,axes,offset,.5*weights,clock,travel,
                        table['opening_rad'],table['polar_rad'],analytic_knockon.coefficients(),N_GROUP/C)
    fallback=N_GROUP/C*np.linalg.norm(model.pos-1000.*path[:3],axis=1)
    return np.maximum(rate,0.),np.divide(when,rate,out=fallback,where=rate>1.e-100)


def beam_sections(row,particle):
    from entrance_track import Aperture
    from replace_prompt_pulse import direct_paths
    from source import trajectory

    template=row['_template']
    candidates={**row.get('_wall_direct_geometry',{}),**direct_paths(row)}
    aperture=Aperture()
    previous=None
    for column,(kind,path) in sorted(candidates.items()):
        if kind!=particle or path[10]<=0. or not 0<column<len(template.amplitudes):
            continue
        time=int(template.time_groups[column-1])
        if previous is None:
            if (abs(path[2]-aperture.z)>.006 or np.linalg.norm(path[:2])>aperture.radius+1.e-7
                    or path[5]<.90 or path[9]*path[10]<.020):
                continue
        elif (column!=previous[0]+2 or time!=previous[2] or np.linalg.norm(path[:3]-previous[1])>.002):
            continue
        yield column,path
        previous=column,.001*trajectory(path,np.ones(1))[0][0],time


def attach(choice,row,particle,sections):
    from matched_light_fields import counted,overlap
    from physical_pulse import wavefront
    from receiver_dispersion import rescore
    from value_only_receiver import receiver_values

    t=row['_template']
    amps=row['_rates'].sum(0)
    gains,clocks,shapes,centers,strength=[],[],[],[],[]
    limits=dict(t.limits)
    model=choice.model
    for column,path in sections:
        core=receiver_values(model.pos,model.normals,path,8,particle)[0]
        total=core.sum()
        if amps[column]<1. or total<=1.e-20 or overlap(core/total,t.shapes[column])<.97:
            continue
        response=amps[column]/(1000.*path[9]*path[10]*total)
        coarse,_=wave(model,path,particle,12)
        fine,arrive=wave(model,path,particle,24)
        mass=fine.sum()
        pe=response*mass
        if pe<=.20 or np.sum(abs(fine-coarse))>1.e-3*mass:
            continue
        parent=wavefront(model.pos,model.normals,path,particle,order=8)[0][0]
        offset=t.shapes[column]@(t.center[:,column-1]-parent)
        shapes.append(fine/mass)
        centers.append(arrive+offset)
        strength.append(pe)
        gain=int(t.intensity_groups[column])
        gains.append(gain)
        clocks.append(int(t.time_groups[column-1]))
        if gain in limits:
            bound=limits[gain]
            limits[gain]=bound+pe if np.isscalar(bound) else tuple(x+pe for x in bound)
    if sum(strength)<=1.:
        return None
    groups=counted(row)
    template=replace(t,label='timed_beam_delta_'+row['label'],shapes=np.vstack([t.shapes,*shapes]),
                     center=np.column_stack([t.center,*centers]),amplitudes=np.r_[amps,strength],
                     intensity_groups=np.r_[t.intensity_groups,gains],time_groups=np.r_[t.time_groups,clocks],
                     limits=limits,core_groups=groups)
    result=choice.fit(template,iterations=24,initial_clocks=row['clocks'])
    if (result is None or result['count']!=row['count']
            or any(n['gate_pmt_support']<choice.minimum for n in result['neighborhoods'])):
        return None
    result.update(_kept=groups,scattering_cost=row.get('scattering_cost',0.))
    for name in ('_transport','_hard_dimension','_wall_direct_geometry','_electron_paths'):
        if name in row:
            result[name]=row[name]
    return rescore(choice,[result])[0]


def preserves(choice,lead,rival):
    old=lead['fractions']['prompt'][:,1:]
    new=rival['fractions']['prompt'][:,1]
    cap=choice.q
    mass=cap@old
    retained=cap@np.minimum(old,new[:,None])
    primary=int(mass.argmax())
    if retained[primary]<.93*mass[primary]:
        return False
    return (2.*(cap@np.minimum(old.sum(1),new))>=.94*(mass.sum()+cap@new)
            and mass.sum()-retained.sum()<=2.*choice.minimum)


def retains_reported_support(choice, lead, rival):
    from expected_dice import partition
    from photon_partition import photon_numbers
    from wcte.counting import track_counting

    pmts = choice.event.pmt_ids
    photons = photon_numbers(choice.model.q)
    cap = np.minimum(choice.model.q, 2.)
    high, low = (partition(row['fractions']['prompt'], photons, cap, pmts) for row in (lead, rival))
    old = high[:, 1:]
    lost = np.maximum(old-low[:, 1, None], 0.)
    minimum = track_counting.get().min_unique_pmts
    for light, omitted in zip(old.T, lost.T, strict=True):
        if cap @ omitted > .5*(cap @ light) and len(np.unique(pmts[omitted >= .5])) >= minimum:
            return False
    return True


def common_contour(choice,upper,lower,particle):
    from shared_residual_ring import cone_distance,group_clocks
    from wcte.counting import track_counting

    sections=tuple(beam_sections(lower,particle))
    if not sections:
        return False
    charge=choice.q[:,None]*upper['fractions']['prompt'][:,1:]
    one=choice.q*lower['fractions']['prompt'][:,1]
    total=charge.sum(0)
    if np.any(np.minimum(charge,one[:,None]).sum(0)<.98*total):
        return False
    ix=choice.model.ix
    radius=track_counting.get().merge_angle_rad/np.sqrt(2.)
    angle=np.column_stack([cone_distance(choice.model.pos[ix],path,particle) for _,path in sections])
    wavefront=group_clocks(lower,[(column,) for column,_ in sections],ix)
    inside=angle<=radius
    pulse=abs(wavefront-choice.selection.time[:,None])<=2.*choice.selection.width[ix,None]
    return bool(np.all(inside.any(1)@charge>=.98*total) and np.all((inside&pulse).any(1)@charge>=.90*total))


def compare(choice,rows,particle):
    from beam_footprint_split import resolved_section
    from calibrated_receiver_review import interleaving,profile
    from charge_time_merge import independently_illuminated
    from matched_light_fields import counted
    from simultaneous_turns import point
    from within_module_pattern import supports_merge

    if particle not in ('pion','proton'):
        return rows
    lead=max(rows,key=lambda r:point(r,choice.event))
    if (lead['count']!=2 or '_template' not in lead or lead.get('resolved_ring_credit')
            or lead.get('visible_charge_credit') or lead.get('electron_turn_posterior')):
        return rows
    if len(counted(lead))!=2 or independently_illuminated(lead,(0,1),choice.event,choice.q):
        return rows
    # A resolved piece of a measured charged trajectory keeps its identity.
    if lead.get('_transport') is not None:
        if all(resolved_section(lead,g) for g in counted(lead)):
            return rows
    baseline=point(lead,choice.event)
    nearby=[]
    for candidate in sorted((r for r in rows if r['count']==1 and '_template' in r
                            and baseline-point(r,choice.event)<=8.*np.log(max(2,len(choice.q)))),
                             key=lambda r:-point(r,choice.event)):
        paths=tuple(beam_sections(candidate,particle))
        if paths and (preserves(choice,lead,candidate) or common_contour(choice,lead,candidate,particle)):
            nearby.append((candidate,paths))
        if len(nearby)>=3:
            break
    if not nearby:
        return rows
    lower=[changed for original,paths in nearby
           if (changed:=attach(choice,original,particle,paths)) is not None
           and point(changed,choice.event)>baseline and preserves(choice,lead,changed)]
    if not lower:
        return rows
    competition=[lead]
    for higher in sorted((r for r in rows if r['count']==2 and '_template' in r
                          and baseline-point(r,choice.event)<=3.*np.log(max(2,len(choice.q)))),
                         key=lambda r:-point(r,choice.event))[:6]:
        paths=tuple(beam_sections(higher,particle))
        if paths and (candidate:=attach(choice,higher,particle,paths)) is not None:
            competition.append(candidate)
    upper=max(competition,key=lambda r:point(r,choice.event))
    upper_score=point(upper,choice.event)
    lower=[r for r in lower if point(r,choice.event)>upper_score]
    if not lower:
        return rows
    model=choice.model
    patterns=(interleaving(model),(model.active%100+model.active//100)%2)
    reference=profile(choice,upper,patterns)
    for candidate in sorted(lower,key=lambda r:-point(r,choice.event)):
        if not retains_reported_support(choice,lead,candidate):
            continue
        diff=point(candidate,choice.event)-upper_score
        agreement=profile(choice,candidate,patterns)-reference+diff
        if min(agreement)>0.:
            return [*rows,dict(candidate,_timed_beam_delta=True)]
        if max(agreement)>0. and common_contour(choice,upper,candidate,particle):
            if supports_merge(choice,upper,candidate,diff):
                label='timed_beam_shared_contour_'+candidate['label'].removeprefix('timed_beam_delta_')
                return [*rows,dict(candidate,label=label,_timed_beam_delta=True)]
    return rows
