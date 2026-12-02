"""Profile a finite electromagnetic shower through the track counting energy threshold."""
from dataclasses import replace
from functools import lru_cache
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize
from conversion_light import response
from local_interaction import direction_chart
from material import material
from simultaneous_turns import point


@lru_cache(maxsize=1)
def spectrum():
    from cascade_visible_light import material_table
    energy, cosines, light, shifts=material_table()
    density=np.ascontiguousarray(light.mean(0).transpose(1,0,2))
    moments=shifts.mean(0)
    water=material('electron')
    nodes=np.zeros((len(energy),2,2));fractions=np.full_like(nodes,.5)
    phases=np.zeros_like(nodes);centroid=np.empty(len(energy))
    # LicketyFit's finite Michel-electron geometry represents each positive
    # emission-depth distribution by two nodes matching its first three moments.
    # Apply that rule separately above/below the ring margin using the water
    # range table, so the construction also covers non-Michel conversion energies.
    for j,e in enumerate(energy):
        ran=float(water['range_at'](e))
        s=np.linspace(0.,ran,97)
        k=water['energy_at'](np.maximum(0.,ran-s))
        beta=np.sqrt(1.-(1.+k/water['mass'])**-2)
        v=water['scatter_at'](np.maximum(0.,ran-s))-water['scatter_at'](ran)
        projected=cumulative_trapezoid(np.exp(-v),s,initial=0.)
        lum=np.maximum(0.,1.-1./(water['index']*beta)**2)
        above=ran-s>=water['margin_mm']
        flux=np.trapz(density[:,j],cosines,axis=-1)
        centroid[j]=np.average(moments[0,j],weights=np.maximum(flux,1.e-20))
        mean_time=np.average(moments[1,j],weights=np.maximum(flux,1.e-20))
        for group,mask in enumerate((above,~above)):
            w=lum*mask
            pos=moments[0,j,group]
            offsets=np.zeros(2)
            if w.sum()>1.e-5 and np.count_nonzero(w)>1:
                center=np.average(projected,weights=w)
                delta=projected-center
                var=np.average(delta**2,weights=w)
                if var>1.e-8:
                    skew=np.average(delta**3,weights=w)/var**1.5
                    root=.5*(skew+np.copysign(np.hypot(skew,2.),skew))
                    lo,hi=sorted((root,-1./root))
                    offsets=np.sqrt(var)*np.array([lo,hi])
                    fractions[j,group]=[hi/(hi-lo),-lo/(hi-lo)]
            nodes[j,group]=(pos-centroid[j]+offsets)*.001
            phases[j,group]=(moments[1,j,group]-mean_time+offsets)/299.792458
    return energy,cosines,density,nodes,phases,fractions,centroid


def fit(choice,old,spot):
    from selected_pulse import score_for_centers
    from wctering.likelihood.geometry import NORMALS,UPPER
    m=choice.model;t=old['_template'];base=old['_rates']
    times=t.center+np.asarray(old['clocks'])[t.time_groups]
    ax=spot['axis'];frame=direction_chart(ax)
    es,co,shapes,displacement,delay,fraction,centroid=spectrum()
    pts=np.ascontiguousarray(m.pos*.001);obs=choice.selection
    likelihood=score_for_centers(obs,times)
    water=material('electron')
    margin=float(water['energy_at'](water['margin_mm']))
    start=np.r_[spot['position'],0.,0.,np.log(max(margin+1.,spot['energy'])),spot['clock'],0.,0.]
    bounds=[(-1.9,1.9)]*3+[(-1.8,1.8)]*2+[(np.log(margin+.001),np.log(es[-1])),
             (obs.gate[0]-28.,obs.gate[1]+4.),(-4.,2.),(-1.2,.8)]
    def evaluate(v,report=False):
        en=np.exp(v[5]);idx=np.clip(np.searchsorted(es,en)-1,0,len(es)-2)
        inv=1./(es[idx+1]-es[idx]);w=(en-es[idx])*inv
        axis=ax+v[3:5]@frame;norm=np.linalg.norm(axis);axis/=norm
        du=(frame-(frame@axis)[:,None]*axis)/norm
        def interp(z):return (1.-w)*z[idx]+w*z[idx+1],en*inv*(z[idx+1]-z[idx])
        shifts,ds=interp(displacement);flights,df=interp(delay);weights,dw=interp(fraction)
        base_field=base*np.r_[np.exp(v[7]),np.full(base.shape[1]-1,np.exp(v[8]))]
        rate=[];clocks=[];terms=[];violation=0.;vgrad=np.zeros(9)
        for g in range(2):
            for b in range(2):
                node=v.copy();node[:3]+=axis*shifts[g,b];node[6]+=flights[g,b]
                light,arrival,jac,tj=response(node,ax,frame,pts,m.normals,es,co,shapes[g],m.response)
                pos=shifts[g,b]*du
                jac[:,3:5]+=jac[:,:3]@pos.T
                jac[:,5]+=ds[g,b]*(jac[:,:3]@axis)
                dr=weights[g,b]*jac
                dr[:,5]+=dw[g,b]*light
                dt=np.column_stack([tj,tj@pos.T,ds[g,b]*(tj@axis)+df[g,b],np.ones(len(tj))])
                terms.append((dr,dt));rate.append(weights[g,b]*light);clocks.append(arrival)
                # The reconstruction may move a starting point into water.
                # Independently reject paths whose emitting nodes leave it.
                gap=np.maximum(NORMALS@node[:3]-UPPER+.0002,0.)
                if weights[g,b]>.001 and light.sum()>.0001:
                    pv=gap@NORMALS
                    violation+=gap@gap;vgrad[:3]+=2.*pv
                    vgrad[3:5]+=2.*pos@pv;vgrad[5]+=2.*ds[g,b]*(axis@pv)
        field=np.column_stack([base_field,*rate]);clock=np.column_stack([times,*clocks])
        if report:return field,np.column_stack(clocks)-v[6],violation,np.interp(en,es,centroid),axis
        joint,hr,ht=likelihood(field,clock)
        ll,ng=m.obs.score(field.sum(1),m.ix)
        wt=choice.time_weight
        val=(1.-wt)*ll+wt*joint.sum()-2.e5*violation
        qr=wt*hr-(1.-wt)*ng[:,None]
        grad=-2.e5*vgrad;ic=len(t.amplitudes)
        for h,(dr,dt) in enumerate(terms):
            grad[:6]+=qr[:,ic+h]@dr
            grad[:7]+=wt*(ht[:,ic-1+h]@dt)
        grad[7]+=qr[:,0]@base_field[:,0]
        grad[8]+=(qr[:,1:ic]*base_field[:,1:ic]).sum()
        return -val/m.total,-grad/m.total
    start[6]=np.clip(start[6],*bounds[6])
    best=None
    for seed in (start[5],min(np.log(es[-1]),start[5]+np.log(2.))):
        v=start.copy();v[5]=seed
        out=minimize(evaluate,v,jac=True,method='L-BFGS-B',bounds=bounds,options=dict(maxiter=25,maxls=12,ftol=2.e-8,gtol=8.e-6))
        state=evaluate(out.x,True)
        if state[2]>1.e-6 or not np.isfinite(out.fun):continue
        if best is None or best[0]>out.fun:best=out.fun,out.x,state
    if best is None:return None
    _,x,(field,ct,_,offset,u)=best
    n=base.shape[1];mass=field.sum(0);tail=mass[n:].sum()
    if mass[n:n+2].sum()<1.:return None
    ag=int(t.intensity_groups.max())+1
    groups=(*old.get('_kept',t.core_groups),(n,n+1))
    temp=replace(t,label='conversion_shower_'+old['label'],
          shapes=np.vstack([t.shapes,field[:,n:].T/np.maximum(mass[n:,None],1.e-30)]),
          center=np.column_stack([t.center,ct]),amplitudes=mass,core_groups=groups,
          time_groups=np.r_[t.time_groups,np.full(4,len(old['clocks']),int)],
          intensity_groups=np.r_[t.intensity_groups,np.full(4,ag,int)],dimensions=t.dimensions+6,
          limits={**t.limits,ag:(tail,tail)})
    result=choice.fit(temp,iterations=24)
    if result is None:return None
    kept=[i for i,r in enumerate(result['neighborhoods']) if r['gate_pmt_support']>=choice.minimum]
    result['neighborhoods']=[result['neighborhoods'][i] for i in kept];result['count']=len(kept)
    result['_kept']=tuple(groups[i] for i in kept)
    for label,f in result['fractions'].items():
        s=f[:,1+np.asarray(kept,int)];result['fractions'][label]=np.column_stack([1.-s.sum(1),s])
    en=float(np.exp(x[5]))
    path=np.r_[x[:3]-offset*.001*u,u,np.zeros(3),float(water['range_at'](en))*.001,1.,np.log(.045)]
    result['_electron_paths']=[*old.get('_electron_paths',[]),((n,n+1),path)]
    result['shower_energy_mev']=en
    result['_gamma_origin']=(old,dict(position=x[:3],axis=u,energy=en,clock=x[6]))
    result['_photon_site'] = (t, x[:3], u, None)
    for name in ('_transport','_hard_dimension','scattering_cost'):
        if name in old:result[name]=old[name]
    return result


def compare(choice,trials):
    ranked={}
    for r in trials:
        spot=r.get('_conversion_spot')
        if spot is None:continue
        k=r['count']
        if k not in ranked or point(r,choice.event)>point(ranked[k],choice.event):ranked[k]=r
    out=[]
    for t in ranked.values():
        # A fully stopped subthreshold electron can still compete with a brighter
        # one. The direct/photoelectron fit decides whether the core is visible.
        if t['_conversion_spot']['energy']<.55*material('electron')['energy_at'](material('electron')['margin_mm']):continue
        candidate=fit(choice,t['_conversion_base'],t['_conversion_spot'])
        if candidate is not None:out.append(candidate)
    return out
