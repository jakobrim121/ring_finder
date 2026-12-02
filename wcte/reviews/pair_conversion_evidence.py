"""Marginalize the shared energy split of a photon converting into two measured charged arms."""
from dataclasses import replace
from functools import lru_cache
import numpy as np
from scipy.special import roots_legendre,logsumexp

from conversion_cascade_fit import spectrum
from conversion_light import fit_spot
from local_interaction import direction_chart
from material import material
from simultaneous_turns import point


@lru_cache(maxsize=1)
def sharing():
    node,weight=roots_legendre(7)
    # Charge-sign symmetry allows integration on half the pair spectrum.
    x=.25*(1.+node)
    prior=weight*(1.-4./3.*x*(1.-x))
    return x,prior/prior.sum()


def interp(grid,table,energy):
    j=int(np.clip(np.searchsorted(grid,energy)-1,0,len(grid)-2))
    w=np.clip((energy-grid[j])/(grid[j+1]-grid[j]),0.,1.)
    return (1.-w)*table[j]+w*table[j+1]


@lru_cache(maxsize=1)
def pair_spectrum():
    es,co,forms,place,time,weights,centroids=spectrum()
    light=forms.sum(0)
    share,prob=sharing()
    result=np.zeros_like(light)
    for j,gamma in enumerate(es):
        available=max(gamma-2.*.51099895,0.)
        for h,x in enumerate(share):
            for a in (x,1.-x):
                kinetic=available*a
                if kinetic>es[0]:
                    result[j]+=prob[h]*interp(es,light,kinetic)
    return es,co,np.ascontiguousarray(result)


def pair_probability(energy):
    # LicketyFit Michel cascade_wavefront.gamma_family: Klein--Nishina
    # scattering per water electron and the NIST total attenuation of water.
    mu,w=roots_legendre(48)
    ratio=1./(1.+energy*(1.-mu)/.51099895)
    angular=ratio**2*(ratio+1./ratio-(1.-mu*mu))
    compton=.9982*6.02214076e23*10./18.01528*np.pi*(2.8179403262e-13)**2*(w@angular)
    grid=(.5,.8,1.,1.25,1.5,2.,3.,4.,5.,6.,8.,10.,15.,20.)
    att=(.09687,.07865,.07072,.06323,.05754,.04942,.03969,.03403,.03031,.02770,.02429,.02219,.01941,.01813)
    rate=.9982*np.interp(energy,grid,att)
    if energy>20.:
        rate+=(7./(9.*36.08)-rate)*(1.-20./energy)**2
    return max(0.,1.-compton/max(rate,compton))


def arm_fields(model,birth,axis,energy):
    from timed_charged_light import projected_aperture
    from wctering.likelihood.geometry import NORMALS,UPPER
    from wctering.seeding.coherent_timing import C,N_GROUP
    from cascade_visible_light import material_table
    es,co,shapes,position,phase,weights,centroid=spectrum()
    k=np.clip(energy,es[0],es[-1])
    if energy<=es[0]:
        return None
    pos=interp(es,position,k)+np.interp(k,es,centroid)*.001
    brightness=np.stack([interp(es,a,k) for a in shapes])
    shares=np.trapz(brightness,co,axis=-1)
    if shares.sum()<=0.:return None
    absolute_time=interp(es,material_table()[-1].mean(0)[1],k)
    ct=interp(es,phase,k)+np.average(absolute_time,weights=shares)/C
    w=interp(es,weights,k)
    xyz=birth+pos.ravel()[:,None]*axis
    in_water=np.all(xyz@NORMALS.T<=UPPER+.0002,axis=1)
    # Conversion arms can run out of the detector. Integrate only emitting
    # nodes inside the surveyed water envelope.
    delta=model.pos[None]*.001-xyz[:,None]
    dist=np.maximum(np.linalg.norm(delta,axis=2),.0001)
    ray=delta/dist[:,:,None]
    aperture=projected_aperture(-np.einsum('kij,ij->ki',ray,model.normals))
    angle=ray@axis
    rates=model.response*1.e-6*aperture/(dist*dist+.01)
    for i in range(4):
        rates[i]*=in_water[i]*w.flat[i]*np.interp(angle[i],co,brightness[i//2])
    times=ct.ravel()[:,None]+N_GROUP*1000.*dist/C
    # Each arm's core/tail retains its intensity-weighted photon clock.
    fields=rates.reshape(2,2,-1).sum(1)
    wave=(rates*times).reshape(2,2,-1).sum(1)/np.maximum(fields,1.e-30)
    no=fields<=1.e-19
    wave[no]=times.reshape(2,2,-1).mean(1)[no]
    return fields,wave


def evaluate(choice,old,spot):
    from wctering.likelihood.geometry import NORMALS,UPPER
    from charge_starts import allowed_chord
    model=choice.model
    water=material('electron')
    es,co,grid=pair_spectrum()
    margin=float(water['energy_at'](water['margin_mm']))
    # Refit total photon energy, direction and optical center before resolving
    # the two arms. The initial broad seed is allowed to move across the margin.
    fit=fit_spot(choice,old,None,(),minimum=margin+2.*water['mass'],maximum=es[-1],
                 start=dict(spot,energy=min(es[-1],max(1.4*margin,spot['energy']))),spectrum=(es,co,grid))
    if fit is None:return []
    gamma=fit['energy'];available=gamma-2.*water['mass']
    if gamma<margin+2.*water['mass']:return []
    z,prior=sharing();t=old['_template'];field=old['_rates'];n=field.shape[1]
    known=old.get('_kept',t.core_groups);candidate=[]
    E0,rel,density,dz,dt,w,centroid=spectrum()
    light=density.sum(0)
    for h,(x,prob) in enumerate(zip(z,prior)):
        pair=np.array([1.-x,x])*available
        energies=pair[pair>=es[0]]
        masses=[np.trapz(interp(es,light,e),co) for e in energies]
        if not masses or sum(masses)<=0:continue
        center=np.average(np.interp(energies,es,centroid),weights=masses)*.001
        birth=fit['position']-center*fit['axis']
        if min(UPPER-NORMALS@birth)<-.015:continue
        pieces=[];arms=[];transported=[]
        for e in energies:
            arm=arm_fields(model,birth,fit['axis'],e)
            if arm is None:continue
            groups,times=arm
            a=n+len(pieces)*2
            ran=float(water['range_at'](e))*.001
            chord=allowed_chord(birth,fit['axis'])
            if chord is None or chord[0]>.002:continue
            p=np.r_[birth,fit['axis'],np.zeros(3),ran,min(1.,max(.0001,chord[1])/ran),np.log(.045)]
            pieces.append(arm);transported.append(e)
            if e>margin and groups[0].sum()>1.:arms.append(((a,),p))
        if not pieces:continue
        total=np.concatenate([p[0] for p in pieces]);wave=np.concatenate([p[1] for p in pieces])
        strength=total.sum(1);ng=len(strength);k=int(t.intensity_groups.max())+1
        if not strength.sum()>1.:continue
        cores=(*known,*(g for g,_ in arms))
        if not cores:continue
        temp=replace(t,label='photon_pair_'+old['label'],shapes=np.vstack([t.shapes,total/np.maximum(strength[:,None],1.e-30)]),
              center=np.column_stack([t.center,wave.T]),amplitudes=np.r_[fit['old_amplitudes'],strength],core_groups=cores,
              time_groups=np.r_[t.time_groups,np.full(ng,len(old['clocks']),int)],
              intensity_groups=np.r_[t.intensity_groups,np.full(ng,k,int)],dimensions=t.dimensions+6,
              limits={**t.limits,k:(strength.sum(),strength.sum())})
        r=choice.fit(temp,iterations=19)
        if r is None:continue
        keep=[i for i,v in enumerate(r['neighborhoods']) if v['gate_pmt_support']>=choice.minimum]
        r['count']=len(keep);r['neighborhoods']=[r['neighborhoods'][j] for j in keep]
        r['_kept']=tuple(cores[j] for j in keep)
        for name,f in r['fractions'].items():
            v=f[:,1+np.array(keep,dtype=int)];r['fractions'][name]=np.column_stack([1.-v.sum(1),v])
        r['_electron_paths']=[*old.get('_electron_paths',()),*arms]
        r['_pair_configuration']=(n,birth,fit['axis'],tuple(transported))
        for key in ('_transport','_hard_dimension'):
            if key in old:r[key]=old[key]
        val=(1.-choice.time_weight)*r['charge']+choice.time_weight*r['joint']
        candidate.append((r,val,np.log(prob)))
    out=[]
    for k in sorted({r['count'] for r,v,p in candidate}):
        subgroup=[(r,v,p) for r,v,p in candidate if r['count']==k]
        r,v,_=max(subgroup,key=lambda row:row[1]+row[2])
        value=logsumexp([s+w for _,s,w in subgroup])+np.log(max(1.e-12,pair_probability(gamma)))
        r.update(scattering_cost=old.get('scattering_cost',0.)+2.*(v-value),gamma_energy_mev=float(gamma))
        r['_photon_site'] = (t, fit['position'], fit['axis'], float(gamma))
        out.append(r)
    return out


def compare(choice,trials):
    modes={}
    for r in trials:
        if '_gamma_origin' in r:
            old,spot=r['_gamma_origin']
        elif '_conversion_spot' in r:
            old,spot=r['_conversion_base'],r['_conversion_spot']
        else:continue
        if spot['energy']<18. or r['count']>3:continue
        i=old['count']
        if i not in modes or point(r,choice.event)>modes[i][0]:modes[i]=point(r,choice.event),old,spot
    result=[]
    for _,old,spot in modes.values():result.extend(evaluate(choice,old,spot))
    return result
