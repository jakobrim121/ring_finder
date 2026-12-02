"""Resolve oppositely deflected conversion arms about one measured shower direction."""
from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.special import logsumexp, roots_laguerre

from local_interaction import direction_chart
from material import material
from pair_conversion_evidence import arm_fields
from simultaneous_turns import point


@lru_cache(maxsize=1)
def angles():
    squared, weight = roots_laguerre(2)
    phi = np.arange(8) * (2.*np.pi/8.)
    xy = np.stack([np.cos(phi),np.sin(phi)],axis=1)
    return (np.sqrt(2.*squared)[:,None,None]*xy[None]).reshape(-1,2), np.repeat(weight/len(phi),len(phi))


def angular_variance(energy):
    m = material('electron')
    ran = float(m['range_at'](energy))
    s = np.linspace(0.,ran,65)
    remain = np.maximum(0.,ran-s)
    e = m['energy_at'](remain)
    b2 = 1.-(1.+e/m['mass'])**-2
    light = np.maximum(0.,1.-1./(m['index']**2*b2))
    # The angular increment at s rotates all light emitted afterwards.
    # Integrating squared remaining light against the scattering power gives
    # the variance of the luminous mean direction in one transverse dimension.
    weights = np.cumsum(.5*(light[:-1]+light[1:])[::-1])[::-1]
    weights /= max(weights[0],1.e-15)
    power = np.maximum(0.,np.diff(m['scatter_at'](remain)))
    return float(power@(weights*weights) + (m['mass']/max(energy,m['mass']))**2)


def separated(choice, trial):
    from charge_starts import allowed_chord
    from prompt_ownership import ownership
    model = choice.model
    t = trial['_template']
    idx, birth, axis, energies = trial['_pair_configuration']
    if len(energies)!=2 or min(energies)<=1.:
        return []
    old = trial['_rates']
    relative = old[:,idx:].sum(0).reshape(2,2).sum(1)
    if min(relative)<1.:
        return []
    relative /= relative.sum()
    sigma = np.sqrt(sum(angular_variance(e) for e in energies))
    xy, prior = angles()
    frame = direction_chart(axis)
    fields, clocks, axes = [], [], []
    for z in xy:
        vector=z@frame
        radius=np.linalg.norm(vector)
        direction=vector/radius
        opening=sigma*radius*np.array([relative[1],-relative[0]])
        dirs=np.cos(opening)[:,None]*axis+np.sin(opening)[:,None]*direction
        q=[arm_fields(model,birth,ax,e) for ax,e in zip(dirs,energies)]
        if any(a is None for a in q):
            return []
        fields.append(np.vstack([q[0][0],q[1][0]]))
        clocks.append(np.vstack([q[0][1],q[1][1]]))
        axes.append(dirs)
    fields=np.asarray(fields)
    # The tabulated cascade already includes angular diffusion. Normalize the
    # conditional fields so integration over the relative axes restores it.
    law=np.einsum('h,hji->ji',prior,fields)
    reference=old[:,idx:].T
    fields *= np.divide(reference,law,out=np.zeros_like(law),where=law>1.e-19)
    fields[:,law<=1.e-19]=reference[law<=1.e-19]
    masses = fields.sum(2)
    common=t.center+np.asarray(trial['clocks'])[t.time_groups]
    clock=trial['clocks'][t.time_groups[idx-1]]
    groups=t.core_groups
    masks=np.array([sum(1<<int(j) for j in g) for g in groups],np.int64)
    sel=choice.selection
    by_count={}
    for h, field in enumerate(fields):
        rates=np.column_stack([old[:,:idx],field.T])
        times=np.column_stack([common[:,:idx-1],clocks[h].T+clock])
        jt=sel.score(rates,times)[0].sum()
        ql=model.obs.score(rates.sum(1),model.ix)[0]
        ll=(1.-choice.time_weight)*ql+choice.time_weight*jt
        _,present=ownership(sel.time,sel.gate,rates[model.ix],times[model.ix],sel.width[model.ix],
                            model.obs.offsets,model.obs.coefficients,masks)
        count=int((present.sum(0)>=choice.minimum).sum())
        by_count.setdefault(count,[]).append((h,ll,np.log(prior[h])))
    out=[]
    water=material('electron')
    for k,values in by_count.items():
        h,raw,_=max(values,key=lambda v:v[1]+v[2])
        if not np.all(np.isfinite(masses[h])):
            continue
        group=t.intensity_groups[idx]
        limits={**t.limits,group:(masses[h].sum(),masses[h].sum())}
        updated=replace(t,label='separated_'+t.label,shapes=np.vstack([t.shapes[:idx],fields[h]/np.maximum(1.e-30,masses[h,:,None])]),
                        center=np.column_stack([t.center[:,:idx-1],clocks[h].T]),amplitudes=np.r_[old[:,:idx].sum(0),masses[h]],limits=limits)
        fitted=choice.fit(updated,iterations=19)
        if fitted is None:
            continue
        take=[j for j,g in enumerate(fitted['neighborhoods']) if g['gate_pmt_support']>=choice.minimum]
        if len(take)!=k:
            continue
        fitted['_kept']=tuple(groups[j] for j in take)
        fitted['count']=k
        fitted['neighborhoods']=[fitted['neighborhoods'][j] for j in take]
        for name,f in fitted['fractions'].items():
            f=f[:,1+np.asarray(take,int)]
            fitted['fractions'][name]=np.column_stack([1.-f.sum(1),f])
        paths=[(g,p) for g,p in trial.get('_electron_paths',[]) if max(g)<idx]
        for j,(e,dx) in enumerate(zip(energies,axes[h])):
            g=(idx+2*j,)
            chord=allowed_chord(birth,dx)
            if g not in fitted['_kept'] or chord is None or chord[0]>.002:
                continue
            ran=water['range_at'](e)*.001
            p=np.r_[birth,dx,np.zeros(3),ran,min(1.,max(.0001,chord[1])/ran),np.log(.045)]
            paths.append((g,p))
        fitted['_electron_paths']=paths
        marginal=logsumexp([v+w for _,v,w in values])
        fitted['scattering_cost']=trial.get('scattering_cost',0.)+2*(raw-marginal)
        for key in ('_transport','_hard_dimension'):
            if key in trial:fitted[key]=trial[key]
        out.append(fitted)
    return out


def compare(choice, records):
    selected={}
    for r in records:
        conf=r.get('_pair_configuration')
        if conf is None or len(conf[-1])<2:
            continue
        k=r['count']
        if k not in selected or point(r,choice.event)>point(selected[k],choice.event):
            selected[k]=r
    return [v for r in selected.values() for v in separated(choice,r)]
