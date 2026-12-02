"""Integrate over a common multiple-scattering deflection of an uncounted electron."""
from functools import lru_cache
import math
import numpy as np
from numba import njit
from scipy.special import roots_legendre, logsumexp

from local_interaction import direction_chart


@lru_cache(maxsize=1)
def angles():
    z,w=roots_legendre(4)
    # The magnitude of a pair of independent normal deflections is Rayleigh.
    radial=np.sqrt(-2.*np.log1p(-.5*(z+1.)))
    phi=2.*np.pi*(np.arange(12)+.5)/12.
    return np.repeat(radial,12),np.tile(phi,len(radial)),np.repeat(w/(2.*len(phi)),len(phi))


def emission(energy):
    from angular import normalization
    from material import material
    from optical_calorimeter import energy_yield
    from source import angular_rule,moment_table,polynomial
    m=material('electron');ran=float(m['range_at'](energy))
    if not np.isfinite(ran) or ran<.1:return None
    grid,*co=moment_table()
    # Direct and diffuse light in the existing calibrated cascade table have
    # the same integrated photon units as this integral over a finite path.
    es,_,yt=energy_yield()
    node,weight=roots_legendre(6)
    edges=np.array([0.,.26,.52,.80,1.])
    u=(edges[:-1,None]+np.diff(edges)[:,None]*(node+1.)*.5).ravel()
    ds=(ran*np.diff(edges)[:,None]*weight*.5).ravel()
    S=m['scatter_at'](ran*(1.-u))-m['scatter_at'](ran)
    anchor=float(m['scatter_at'](.48*ran)-m['scatter_at'](ran))
    if anchor<=1.e-10:return None
    scale=np.minimum(S/anchor,1.)
    variance=np.maximum(0.,S-anchor*scale**2)
    kinetic=m['energy_at'](ran*(1.-u))
    beta2=1.-(1.+kinetic/m['mass'])**-2
    table=np.array([[polynomial(b,grid,p)[0] for p in co] for b in beta2])
    keep=table[:,0]>1.e-13
    u,ds,table,scale,variance=u[keep],ds[keep],table[keep],scale[keep],variance[keep]
    theta=table[:,1]/table[:,0]
    chromatic=np.maximum(0.,table[:,2]/table[:,0]-theta**2)
    # Optical instrumental angular width at the same nominal charge-fit resolution.
    # The variance of a Brownian bridge is S - cov(S,Sa)^2 / Sa.
    var=variance+chromatic+np.radians(1.2)**2
    strength=ds*table[:,0]
    strength*=2.*np.pi*float(np.interp(energy,es,yt))/strength.sum()
    norm=np.array([normalization(t,v,*angular_rule())[0] for t,v in zip(theta,var)])
    mean=float(np.average(scale,weights=strength))
    return ran,u,theta,var,strength/norm,(scale-mean)*np.sqrt(anchor),strength/strength.sum()


@njit(cache=True)
def render(pos,normals,center,axis,side,length,u,opening,var,brightness,tilt,weight,radial,gain):
    nh=len(u);out=np.zeros(len(pos))
    axs=np.empty((nh,3));points=np.zeros((nh,3));mean=np.zeros(3)
    for j in range(nh):
        axs[j]=math.cos(radial*tilt[j])*axis+math.sin(radial*tilt[j])*side
        if j:points[j]=points[j-1]+.5*length*(u[j]-u[j-1])*(axs[j]+axs[j-1])
        mean+=weight[j]*points[j]
    for j in range(nh):
        point=points[j]+center-mean
        op=opening[j];variance=var[j];b=gain*brightness[j]
        lo=math.cos(min(math.pi,op+10.*math.sqrt(variance)))
        hi=math.cos(max(0.,op-10.*math.sqrt(variance)))
        for i in range(len(pos)):
            dx=pos[i,0]-point[0];dy=pos[i,1]-point[1];dz=pos[i,2]-point[2]
            d2=dx*dx+dy*dy+dz*dz
            inv=1./math.sqrt(max(1.e-12,d2))
            co=(dx*axs[j,0]+dy*axs[j,1]+dz*axs[j,2])*inv
            if co<lo or co>hi:continue
            dot=-(normals[i,0]*dx+normals[i,1]*dy+normals[i,2]*dz)*inv
            acceptance=cap(dot)[0]
            a=math.acos(min(1.,max(-1.,co)))-op
            out[i]+=b*acceptance*math.exp(-.5*a*a/variance)/(d2+10000.)
    return out


def make(choice,trial):
    from conversion_light import attach
    from wctering.likelihood.geometry import NORMALS,UPPER
    from wctering.likelihood.water_boundary import clearance
    from prompt_ownership import ownership
    spot=trial['_conversion_spot'];old=trial['_conversion_base']
    if 'axis' not in spot:return None
    m=choice.model
    info=emission(spot['energy'])
    if info is None:return None
    length,u,op,var,bright,tilt,w=info
    center=spot['position'];ax=spot['axis']
    if min((UPPER-NORMALS@center).min(),clearance(center,ax,0.)[0].min())*1000.<length:return None
    a,b=direction_chart(ax);radius,phi,weights=angles()
    profiles=np.stack([render(m.pos,m.normals,1000.*center,ax,np.cos(f)*a+np.sin(f)*b,length,u,op,var,bright,tilt,w,r,m.response)
                       for r,f in zip(radius,phi)])
    # Profiled charge and clocks of the non-electron sources are common to
    # the orientations. Marginalizing each photon independently would erase
    # the correlation that a single realized trajectory leaves on the PMTs.
    def likelihood(result):
        from profiled_pulse import measurement, orientation_scores
        t=result['_template']
        times=t.center+np.asarray(result['clocks'])[t.time_groups]
        return orientation_scores(profiles,result['_rates'],times,*measurement(choice.selection),choice.time_weight)
    scores=likelihood(trial)
    j=int(np.argmax(scores+np.log(weights)))
    if profiles[j].sum()<1.e-5:return None
    actual=attach(choice,old,dict(spot,rate=profiles[j]))
    if actual is None:return None
    scores=likelihood(actual)
    total=logsumexp(scores,b=weights)
    # Report a likelihood integrated over the electron orientations and the
    # corresponding expected ownership for the external counted tracks.
    selected=.65*actual['charge']+.35*actual['joint']
    posterior=weights*np.exp(scores-total)
    t=actual['_template'];groups=actual.get('_kept',t.core_groups)
    counts=np.array([sum(1<<j for j in g) for g in groups],np.int64)
    if len(counts):
        field=actual['_rates'][m.ix].copy()
        times=(t.center+np.asarray(actual['clocks'])[t.time_groups])[m.ix]
        s=choice.selection
        mix=np.zeros((len(m.ix),len(groups)));presence=np.zeros_like(mix)
        use=posterior>1.e-7
        for rate,prob in zip(profiles[use],posterior[use]/posterior[use].sum()):
            field[:,-1]=rate[m.ix]
            f,p=ownership(s.time,s.gate,field,times,s.width[m.ix],s.obs.offsets,s.obs.coefficients,counts)
            mix+=prob*np.stack([f[:,list(g)].sum(1) for g in groups],axis=1)
            presence+=prob*p
        keep=presence.sum(0)>=choice.minimum
        actual['_kept']=tuple(g for g,yes in zip(groups,keep) if yes)
        actual['neighborhoods']=[dict(gate_pmt_support=float(v)) for v in presence.sum(0)[keep]]
        actual['count']=int(keep.sum())
        f=mix[:,keep];actual['fractions']['prompt']=np.column_stack([1.-f.sum(1),f])
    actual['label']='realized_'+actual['label']
    actual['scattering_cost']=old.get('scattering_cost',0.)+2*(selected-total)
    return actual


def compare(choice,trials):
    from simultaneous_turns import point
    best={}
    for r in trials:
        if '_conversion_spot' not in r or r['count']>3:continue
        k=r['count']
        if k not in best or point(r,choice.event)>point(best[k],choice.event):best[k]=r
    return [v for r in best.values() if (v:=make(choice,r)) is not None]


from lookup import cap
