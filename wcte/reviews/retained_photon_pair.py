"""Refit a resolved beam trajectory while keeping a separate, short conversion pair."""

import numpy as np

from conversion_cascade_fit import spectrum
from conversion_light import fit_spot
from matched_beam_continuation import BoundedTurn, candidates
from material import material
from pair_conversion_evidence import arm_fields, interp, pair_probability, pair_spectrum, sharing
from ridge_cascade import omit
from simultaneous_turns import candidates as turn_starts, fit_joint, point


def measured_pair(choice, row, beam):
    origin = row.get('_pair_configuration')
    if origin is None or len(origin[-1]) != 2 or '_template' not in row:
        return None
    index, birth, axis, arm_energies = origin
    fields = row['_rates']
    if fields.shape[1] != index + 4:
        return None
    hits = fields[choice.model.ix]
    contribution = hits[:,index:].sum(1)/np.maximum(hits.sum(1),1.e-20)
    light = np.minimum(choice.model.q,2.)*contribution
    independent = light*(1.-beam)
    modules = np.bincount(choice.event.pmt_ids//100,weights=independent)
    support = independent.sum()
    if support < max(3.*choice.minimum,.60*light.sum()) or support**2 < 4.*(modules @ modules):
        return None
    clock = np.asarray(row['clocks'])[row['_template'].time_groups[index-1]]
    return support,index,np.asarray(birth),np.asarray(axis),np.asarray(arm_energies),clock


def bounded_fields(choice, row, info):
    _,index,birth,axis,arm_energies,clock = info
    electron = material('electron')
    threshold = float(electron['energy_at'](electron['margin_mm']))
    if np.max(arm_energies) < threshold:
        t = row['_template']
        rates = row['_rates'][:,index:]
        phase = t.center[:,index-1:] + clock
        gamma = float(arm_energies.sum() + 2.*electron['mass'])
        return rates,phase,gamma
    # The existing pair gave a measured position, direction and clock.
    # Profile a second physical interpretation in which each lepton stops
    # below the counting margin, keeping the total response constrained.
    e,cosine,table=pair_spectrum()
    es,_,arm_density,*_,centroid=spectrum()
    light=arm_density.sum(0)
    base=omit(row,np.arange(index,index+4),6)
    ref_energy=2.*electron['mass']
    maximum=2.*threshold+ref_energy-1.e-3
    origin=birth+axis*.001*float(np.mean(np.interp(arm_energies,es,centroid)))
    seed=dict(position=origin,axis=axis,clock=clock,
              energy=min(maximum,arm_energies.sum()+ref_energy))
    fitted=fit_spot(choice,base,None,(),minimum=threshold+ref_energy,maximum=maximum,
                    start=seed,spectrum=(e,cosine,table))
    if fitted is None:
        return None
    t=base['_template']
    base_rates=base['_rates']
    base_phase=t.center+np.asarray(base['clocks'])[t.time_groups]
    available=fitted['energy']-ref_energy
    sharing_fractions,prior=sharing()
    options=[]
    for x,probability in zip(sharing_fractions,prior,strict=True):
        energies=available*np.array([x,1.-x])
        if np.max(energies)>=threshold or np.min(energies)<=es[0]:
            continue
        strengths=np.array([np.trapz(interp(es,light,k),cosine) for k in energies])
        if strengths.sum()<=0.:
            continue
        offset=float(np.average(np.interp(energies,es,centroid),weights=strengths))
        axis=fitted['axis']
        birth=fitted['position']-.001*offset*axis
        fields=[arm_fields(choice.model,birth,axis,k) for k in energies]
        if any(f is None for f in fields):
            continue
        rates=np.vstack([f[0] for f in fields]).T
        mid=fitted['clock']-offset/299.792458
        phase=np.vstack([f[1] for f in fields]).T+mid
        rate=np.column_stack([base_rates,rates])
        times=np.column_stack([base_phase,phase])
        q=choice.model.obs.score(rate.sum(1),choice.model.ix)[0]
        j=choice.selection.score(rate,times)[0].sum()
        options.append((.65*q+.35*j+np.log(probability),rates,phase))
    strongest=max(options,key=lambda r:r[0],default=None)
    if strongest is None:
        return None
    return strongest[1],strongest[2],float(fitted['energy'])


def compare(choice, leader, records, beam_anchor, particle):
    if (beam_anchor is None or beam_anchor[0] is None or particle not in ('pion','proton')
            or not 1 <= leader['count'] <= 3 or not any('_pair_configuration' in r for r in records)):
        return []
    references = [(start,beam) for _,_,start,beam in candidates(choice,leader,records,particle)[:2]]
    anchor=np.asarray(beam_anchor[1]['parameters'])
    from short_kink import matched

    primary=matched(choice,beam_anchor[0],beam_anchor[1],((0,),),'surveyed_beam')
    if primary is not None and primary['count']==1:
        references.append((None,primary['fractions']['prompt'][:,1]))
    # The measured two-arc beam and the conversion site must account for
    # different sections of the detector, or the fit would count light twice.
    best = None
    for start,beam in references:
        for row in records:
            site=measured_pair(choice,row,beam)
            if site is None:
                continue
            value=point(row,choice.event)
            if best is None or value>best[0]:
                best=value,start,row,site
    if best is None:
        return []
    _,start,row,site=best
    field=bounded_fields(choice,row,site)
    if field is None:
        return []
    rate,phase,gamma=field
    magnitude=rate.sum(0); total=magnitude.sum()
    if total < 2.*choice.minimum:
        return []
    shape=rate.T/np.maximum(1.e-20,magnitude[:,None])
    slots=np.zeros(len(magnitude),dtype=int)
    soft=rate,phase,slots,slots,{2:(total,total)},6,(),shape
    gain=-2.*np.log(max(1.e-12,pair_probability(gamma)))
    output=[]
    straight=fit_joint(choice,(particle,),anchor,soft,True)
    if straight is not None and straight['count']==1:
        straight['label']='beam_with_short_photon_pair'
        straight['scattering_cost']=gain
        output.append(straight)
        proposed=turn_starts(choice,straight,soft,limit=1).get(1)
        if proposed and proposed[0][1]==(particle,particle):
            start=proposed[0][2]
    if start is None:
        return output
    models=(('beam_turn_with_short_photon_pair',True,BoundedTurn),
            ('beam_loss_with_short_photon_pair','inelastic',None))
    for label,mode,chart in models:
        trial=fit_joint(choice,(particle,particle),start,soft,mode,elastic_chart=chart)
        if trial is not None and trial['count']==2:
            trial['label']=label
            trial['scattering_cost']=gain
            output.append(trial)
    return output
