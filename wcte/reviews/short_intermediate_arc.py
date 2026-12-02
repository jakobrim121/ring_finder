"""Find a short charged interval between measured incoming and outgoing arcs."""

import numpy as np

from branch_emission import activated_states, scan
from chain_sources import paths
from charge_probe import charge_state
from charge_starts import recoil_start
from finite_chains import factory
from indirect_light import extend as wall_returns
from matched_elastic_light import matched_light
from material import material
from simultaneous_turns import fit_joint, nuisance, point
from source import trajectory
from terminal_residual import OPENINGS
from timed_charged_light import projected_aperture
from value_only_receiver import kernel
from wide_residual_search import directions
from wcte.counting import track_counting
from wctering.seeding.coherent_timing import C, N_GROUP


def scan_contact(choice, row, origin, phase, tangents, axes):
    model=choice.model
    fixed=row['_rates']
    centers=row['_template'].center+np.asarray(row['clocks'])[row['_template'].time_groups]
    total=fixed.sum(1)
    gap=model.pos-origin*1000.
    distance=np.maximum(1.,np.linalg.norm(gap,axis=1))
    rays=gap/distance[:,None]
    pulse_time=distance*N_GROUP/C+phase
    _,slope,_=choice.selection.score(np.column_stack([fixed,np.zeros(len(total))]),
                                    np.column_stack([centers,pulse_time]))
    _,negative=model.obs.score(total,model.ix)
    gradient=np.clip(choice.time_weight*slope[:,-1]-(1.-choice.time_weight)*negative,-1.,12.)
    information=(1.-model.obs.r)/(1.+1./model.obs.shape)/np.maximum(total,.045)
    incidence=-np.einsum('ij,ij->i',model.normals,rays)
    response=projected_aperture(incidence[:,None])[:,0]/(distance**2+10000.)
    rough,_=scan(rays,response,gradient,information,axes,np.cos(OPENINGS))
    clear=(axes@tangents.T<track_counting.get().merge_cosine).all(1)
    rough[~clear]=0.
    chosen=[]
    for k in np.argsort(-rough.ravel()):
        i,j=np.unravel_index(k,rough.shape)
        if rough[i,j]<1.15:
            break
        u=axes[i]
        if any(u@axis>.969 for axis,_ in chosen):
            continue
        chosen.append((u,OPENINGS[j]))
        if len(chosen)==5:
            break
    return chosen


def starts(choice, row, soft, optics):
    model=choice.model
    parts, x=row['_transport']
    parts=tuple(parts)
    x=np.asarray(x)
    before,after=[p for p,_ in paths(x[:-2])]
    species=parts[1]
    material_table=material(species)
    margin=float(material_table['energy_at'](material_table['margin_mm']))
    axes=np.vstack([directions()[::2],*[np.asarray(g['axes']) for g,_ in optics.values()]])
    tangents=np.array([before[3:6],after[3:6]])
    total_length=before[9]*before[10]
    soft_charge=soft[0].sum(1)
    candidates=[]
    proposed=(parts[0],species,parts[1])
    proto=factory(choice.event,model.bg,proposed,3)
    starts_here=list(activated_states({'_transport':((parts[0],), np.r_[before,x[-2:]])}))
    if not starts_here:
        return []
    clock=starts_here[0][1]+row['clocks'][0]
    for earlier in (0.,.022,.047):
        if total_length-earlier<.025:
            continue
        first=before.copy()
        first[6:9]=0.
        first[10]=(total_length-earlier)/before[9]
        origin=trajectory(first,np.ones(1))[0][0]*.001
        local=scan_contact(choice,row,origin,clock-5.*earlier,tangents,axes)
        for axis, opening in local:
            beta=min(.996,1./(material_table['index']*np.cos(min(.724,opening))))
            kinetic=max(margin+3.,(1./np.sqrt(1.-beta*beta)-1.)*material_table['mass'])
            e=np.clip(kinetic*1.07,margin+2.,.991*material_table['energy'][-1])
            ran=float(material_table['range_at'](e))*.001
            for length in (.018,.035,.062,.105):
                if length>ran:
                    continue
                middle=np.r_[axis,np.zeros(3),ran,length/ran,before[11]]
                final=after[3:].copy()
                final[3:6]=0.
                seed=np.r_[first, middle, final, x[-2:]]
                try:
                    prediction=charge_state(proto,seed,integrate=kernel)[1]+soft_charge
                except (ArithmeticError,ValueError):
                    continue
                score=model.obs.score(prediction,model.ix)[0]
                if np.isfinite(score):
                    candidates.append((score,seed))
    good=[]
    for _, seed in sorted(candidates,key=lambda v:-v[0]):
        short=seed[18]*seed[19]
        direction=seed[12:15]
        if any(abs(short-l)<.03 and direction@u>.95 for l,u in good):
            continue
        repaired=recoil_start(proto,seed)
        if repaired is None or proto.hardware_margin(repaired)<=1.e-6:
            continue
        good.append((short,direction))
        yield proposed,repaired
        if len(good)>=2:
            break


def compare(choice, records, optics):
    lead=max(records,key=lambda r:point(r,choice.event))
    if lead['count'] not in (1,2):
        return []
    cutoff=point(lead,choice.event)-15.*np.log(max(2,len(choice.q)))
    ranked=[]
    for row in records:
        if '_transport' not in row or '_template' not in row:
            continue
        species,_=row['_transport']
        if len(species)!=2 or any(p not in ('pion','proton') for p in species):
            continue
        if len(species)==len(set(species)) and row['count']>0 and point(row,choice.event)>cutoff:
            s=nuisance(row)
            if s is not None:
                ranked.append((point(row,choice.event),row,s))
    if not ranked:
        return []
    _,row,soft=max(ranked,key=lambda r:r[0])
    out=[]
    seeds=list(starts(choice,row,soft,optics))
    shared=matched_light(lead) if lead['count']==1 else None
    contexts=(shared,soft) if shared is not None else (soft,)
    for same_light in contexts:
        for species,x in seeds:
            trial=fit_joint(choice,species,x,same_light,'inelastic')
            if trial is None or trial['count'] < 2:
                continue
            topology = [path for path, _ in paths(np.asarray(trial['parameters'])[:-2])]
            backward_intermediate = topology[0][3:6] @ topology[1][3:6] < 0.
            groups = trial['_kept']
            # A forward intermediate interval needs an independent optical
            # measurement of all three charged intervals. When only two are
            # visible, test the distinct nuclear backscatter topology.
            resolved_sections = all(any(g == (column,) for g in groups) for column in (1, 3, 5))
            if backward_intermediate or resolved_sections:
                trial['label']='short_intermediate_'+trial['label']
                out.append(trial)
        if out:
            break
    if out:
        reflected=wall_returns(choice,max(out,key=lambda r:point(r,choice.event)))
        if reflected is not None and reflected['count']>=2:
            out.append(reflected)
    return out
