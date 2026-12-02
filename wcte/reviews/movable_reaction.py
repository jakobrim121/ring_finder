"""Refit the incoming energy and interaction depth together with a charged recoil."""
import numpy as np
from types import SimpleNamespace
from scipy.optimize import minimize

from branch_emission import activated_states, surplus
from local_interaction import direction_chart
from simultaneous_turns import point


def optimize(choice, old, initial_vertex, species, child):
    from balanced_search import feasible
    from chain_sources import paths
    from finite_chains import factory
    from geometry import hardware_margin
    from light_competition import Template
    from material import material
    from physical_pulse import wavefront
    from source import raw, trajectory
    from timed_track_fit import interval_flight
    from lineage_support import group_sections
    from wctering.likelihood.geometry import NORMALS,UPPER
    from wcte.counting import track_counting

    parts,x=old['_transport'];x=np.asarray(x)
    m=choice.model;water=material(species)
    base=old['_template'];fieldset=old['_rates']
    section_count=len(parts);ncol=1+2*section_count
    vertices=list(activated_states(old))
    site=int(np.argmin([np.linalg.norm(v[0]-initial_vertex[0]) for v in vertices]))
    original=paths(x[:-2]);inc=original[site][0];table=material(parts[site])
    if inc[10]<.0001 or child[10]<.0001:return None
    soft=fieldset[:,ncol:]
    other_time=(base.center+np.asarray(old['clocks'])[base.time_groups])[:,ncol-1:]
    sgroups=np.unique(base.intensity_groups[ncol:],return_inverse=True)[1] if soft.shape[1] else np.zeros(0,int)
    tgroups=np.unique(base.time_groups[ncol-1:],return_inverse=True)[1] if soft.shape[1] else np.zeros(0,int)
    # Center the nuisance clocks at their previously fitted values; the response
    # and all new charged sections share the same absolute photon calibration.
    frame=direction_chart(child[3:6])
    clock0=old['clocks'][0]
    event=SimpleNamespace(pmt_positions_mm=m.pos)
    j=9+9*site
    log_eff=x[-2]
    start=np.r_[np.log(inc[9:11]),0.,0.,np.log(child[9:11]),child[11],0.,0.,0.]
    bounds=[(np.log(max(.001,table['range_at'](table['energy'][0]+.5)*.001)),np.log(.9999*table['maximum_range_mm']*.001)),
            (np.log(.0001),0.),(-1.4,1.4),(-1.4,1.4),
            (np.log(max(.001,water['range_at'](water['energy'][0]+.4)*.001)),np.log(.9999*water['maximum_range_mm']*.001)),
            (np.log(.0001),0.),m.bounds[11],(m.bounds[-2][0]-log_eff,m.bounds[-2][1]-log_eff),(-2.,1.),(-3.,3.)]
    def geometry(z):
        y=x.copy();y[j:j+2]=np.exp(z[:2])
        D=np.zeros((len(x)-2,10));D[j,0]=y[j];D[j+1,1]=y[j+1]
        segments=paths(y[:-2])
        at,J=segments[site];v,_,dv,_=trajectory(at,np.ones(1))
        p=child.copy();p[:3]=v[0]*.001
        axis=child[3:6]+z[2:4]@frame
        norm=np.linalg.norm(axis);p[3:6]=axis/norm
        p[9:11]=np.exp(z[4:6]);p[11]=z[6]
        K=np.zeros((12,10));K[:3]=dv[0]@J@D*.001
        K[3:6,2:4]=(frame-(frame@p[3:6])[:,None]*p[3:6]).T/norm
        K[9,4]=p[9];K[10,5]=p[10];K[11,6]=1.
        return y,[(a,A@D) for a,A in segments],p,K

    def vertex(y):
        return list(activated_states(dict(_transport=(parts,y))))[site]
    def constraints(z):
        y,legs,p,_=geometry(z)
        v=vertex(y);end=p[:3]+p[9]*p[10]*p[3:6]
        outgoing=UPPER-NORMALS@end
        ends=np.concatenate([UPPER-NORMALS@(trajectory(a,np.ones(1))[0][0]*.001) for a,J in legs])
        return np.r_[outgoing,ends,surplus(v,species,p[9],p[3:6])*.001,
                     track_counting.get().merge_cosine-np.array(v[-1])@p[3:6]]
    # Gain, clock and nuisance light are shared by both alternatives. Avoid
    # numerical refits of unchanged material integrals when only the depth changes.
    fixed={}
    def evaluate(z,order=4,report=False):
        y,main,p,K=geometry(z)
        gain=np.exp(log_eff+z[7]);bg=np.exp(z[8])*fieldset[:,0]
        offset=clock0+z[9];der_offset=np.eye(10)[9]
        waves=[];rates=[];charge_jac=[];timing_jac=[];offsets=[]
        for h,((a,D),mass) in enumerate(zip([*main,(p,K)],(*parts,species))):
            if h==len(main):
                offset,der_offset=offsets[site]
            key=(h,order)
            cached=fixed.get(key) if not np.any(D) else None
            if cached is None:
                vals,jacs=raw(m.pos,m.normals,a,order,False,mass)
                time,tj,flight,fj=interval_flight(event,a,mass)
                cached=vals,jacs,time,tj,flight,fj
                if not np.any(D):fixed[key]=cached
            vals,jacs,time,tj,flight,fj=cached
            length=1000.*a[9]*a[10]
            length_gradient=(D[9]/a[9]+D[10]/a[10])
            lines=gain*length*vals
            rates.extend(lines)
            arrival=time+offset
            waves.extend([arrival,arrival])
            charge_jac.append((jacs,D,gain*length,length_gradient))
            timing_jac.append((tj,D,der_offset))
            offset=offset+flight;der_offset=der_offset+fj@D
            offsets.append((offset,der_offset))
        field=np.column_stack([bg,*rates,soft])
        centers=np.column_stack([*waves,other_time])
        joint,dm,dt=choice.selection.score(field,centers)
        charge,neg=m.obs.score(field.sum(1),m.ix)
        val=.65*charge+.35*joint.sum()
        if report:return val,field,y,p,main
        score=.35*dm-.65*neg[:,None]
        grad=np.zeros(10)
        for h,((local,D,gain_length,dlen),(tau,T,dc)) in enumerate(zip(charge_jac,timing_jac)):
            i=1+2*h
            dr=(score[:,i]@local[0]+score[:,i+1]@local[1])*gain_length
            strength=score[:,i]@field[:,i]+score[:,i+1]@field[:,i+1]
            grad+=dr@D+strength*dlen
            grad[7]+=strength
            tim=.35*(dt[:,i-1]+dt[:,i])
            grad+=(tim@tau)@T+tim.sum()*dc
        grad[8]+=score[:,0]@bg
        return -val/m.total,-grad/m.total

    # An extra outgoing particle may require a different incident energy.
    # Increase free entrance range at constant path length until the four-
    # momentum of the residual nucleus is physically allowed.
    for lift in (1.,1.2,1.5,2.,3.):
        start[0]=min(bounds[0][1],np.log(inc[9]*lift))
        start[1]=np.log(inc[9]*inc[10])-start[0]
        if constraints(start).min()>=-1.e-6:break
    else:return None
    result=minimize(evaluate,start,jac=True,method='SLSQP',bounds=bounds,constraints=[dict(type='ineq',fun=constraints)],
                    options=dict(maxiter=25,ftol=2.e-7))
    best=start
    if np.isfinite(result.fun) and constraints(result.x).min()>=-1.e-6 and result.fun<evaluate(start)[0]:
        best=result.x
    val,field,y,p,main=evaluate(best,12,True)
    better,field,y,p,main=evaluate(best,24,True)
    if not np.isfinite(val) or abs(better-val)>.08:return None
    primary=factory(choice.event,m.bg,parts,8)
    if not feasible(primary,y) or any(hardware_margin(a)<1.e-6 for a,_ in [*main,(p,None)]):return None
    # Restore independently integrated core and tail clocks at the fitted paths.
    times=[];offset=0.;vertex_clock=0.
    for h,((a,D),mass) in enumerate(zip([*main,(p,None)],(*parts,species))):
        if h==len(main):offset=vertex_clock
        centers,_,flight=wavefront(m.pos,m.normals,a,mass,order=8)
        times.extend(centers+offset)
        offset+=flight
        if h==site:vertex_clock=offset
    strength=field.sum(0)
    if strength[ncol:ncol+2].sum()<1.:return None
    # Preserve a separately counted source when the parent gains a recoil.
    detached=tuple(tuple(i+2 for i in g) for g in old.get('_kept',base.core_groups) if min(g)>=ncol)
    core=tuple((1+2*h,) for h in range(section_count+1))+detached
    dt=np.r_[np.zeros(2*(section_count+1),int),1+tgroups]
    ag=np.r_[0,np.ones(2*(section_count+1),int),2+sgroups]
    limits={}; hard_mass=strength[1:ncol+2].sum()
    gain=np.exp(log_eff+best[7])
    limits[1]=tuple(hard_mass*np.exp(m.bounds[-2])/gain)
    for k,old_group in enumerate(np.unique(base.intensity_groups[ncol:])):
        if old_group in base.limits:limits[2+k]=base.limits[old_group]
    # The fitted parent already had free range and length. For elastic parents
    # release those two coordinates when computing the comparison penalty.
    dim=base.dimensions+5+2*int('elastic' in old['label'])
    shapes=field.T/np.maximum(strength[:,None],1.e-300)
    shapes[ncol+2:]=base.shapes[ncol:]
    template=Template('coupled_reaction_'+species,shapes,
                      np.column_stack([*times,other_time]),strength,core,dt,dim,limits,ag)
    trial=choice.fit(template,iterations=24)
    if trial is None:return None
    support=[r['gate_pmt_support'] for r in trial['neighborhoods']]
    grouped=group_sections([a for a,_ in main],support[:section_count])
    cg=tuple(tuple(1+2*j for j in group) for group in grouped)+((1+2*section_count,),)+detached
    if cg!=core:
        from dataclasses import replace
        template=replace(template,core_groups=cg)
        trial=choice.fit(template,iterations=22)
        if trial is None:return None
    keep=[i for i,r in enumerate(trial['neighborhoods']) if r['gate_pmt_support']>=choice.minimum]
    trial['_kept']=tuple(cg[i] for i in keep)
    trial['count']=len(keep);trial['neighborhoods']=[trial['neighborhoods'][i] for i in keep]
    for key,f in trial['fractions'].items():
        keep_share=f[:,1+np.asarray(keep,int)]
        trial['fractions'][key]=np.column_stack([1.-keep_share.sum(1),keep_share])
    trial.update(label=template.label+'_'+old['label'],branch_particle=species,
                 branch_kinetic_mev=float(water['energy_at'](p[9]*1000.)),branch_path=p,
                 reaction_site=site,scattering_cost=old.get('scattering_cost',0.))
    trial['_charged_track_columns'] = tuple(1 + 2 * h for h in range(section_count + 1))
    if species in ('pion', 'proton'):
        trial['_localized_recoil'] = dict(parent=1 + 2 * site, daughter=1 + 2 * section_count,
                                          entrance=main[0][0], outgoing=p)
    return trial
