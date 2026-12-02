"""Separate explicit large electron--nucleus scatters from soft multiple scattering in water."""
from functools import lru_cache
import numpy as np
from numba import njit
from scipy.special import ndtri, roots_legendre
from scipy.stats import poisson, qmc


@lru_cache(maxsize=256)
def uniforms(n):
    return qmc.Sobol(d=5*n,scramble=True,seed=71293).random_base2(6).reshape(-1,n,5)


@lru_cache(maxsize=1)
def integrator():
    return roots_legendre(24)


def material_rates(energies,step,cut):
    mass=.51099895
    p2=energies*(energies+2.*mass)
    beta2=p2/(energies+mass)**2
    # Mott cross section integrated in x=sin^2(theta/2) and over azimuth.
    # The water molecule supplies two hydrogen and one oxygen nucleus.
    molecule=.9982e-3*6.02214076e23/18.01528
    coefficient=molecule*(2.+8.**2)*np.pi*(1.43996455e-12)**2/(p2*beta2)
    a=max(1.e-8,np.sin(cut*.5)**2)
    total=1./a-1.-beta2*np.log(1./a)
    length=coefficient*step
    # Remove the projected second moment of the explicit hard scattering
    # from the existing material transport variance, once per transverse axis.
    nodes,weight=integrator()
    ln=.5*np.log(1./a)
    x=np.exp(-ln+ln*nodes)
    angle=2.*np.arcsin(np.sqrt(x))
    projected=.5*angle**2
    moment=ln*((1./x[None,:]-beta2[:,None])*projected)@weight
    return a,length*total,length*moment,beta2


@njit(cache=True)
def largest_angle(a,beta2,p):
    lo=a;hi=1.
    norm=1./a-1.+beta2*np.log(a)
    for j in range(28):
        mid=np.sqrt(lo*hi)
        cdf=(1./a-1./mid-beta2*np.log(mid/a))/norm
        if cdf<p:lo=mid
        else:hi=mid
    return 2.*np.arcsin(np.sqrt(.5*(lo+hi)))


@njit(cache=True)
def add_rutherford(random,regular,a,rate,beta2,sigma):
    out=np.empty((len(random),len(rate),2))
    for i in range(len(random)):
        for j in range(len(rate)):
            out[i,j]=regular[i,j]
            # Maximum of the Poisson marks. Other hard marks are uncommon in a
            # 5 mm increment. Their unresolved variance belongs to the soft part.
            u=max(1.e-14,random[i,j,2])
            q=1.+np.log(u)/max(1.e-16,rate[j])
            if q>0.:
                theta=largest_angle(a,beta2[j],q)
                azimuth=2.*np.pi*random[i,j,3]
                out[i,j,0]+=theta*np.cos(azimuth)
                out[i,j,1]+=theta*np.sin(azimuth)
            out[i,j]/=max(1.e-12,sigma[j])
    return out


def increments(path,sigma,step,cut):
    from material import material
    water=material('electron')
    ran=1000.*path[9]
    energy=water['energy_at'](ran-(np.arange(len(sigma))+.5)*step)
    # Explicitly sample the tail at and above the analysis angle. Smaller
    # deflections can still combine into a countable 1-cm turn in draw_paths.
    a,rate,var,beta2=material_rates(energy,step,cut)
    u=uniforms(len(sigma))
    regular=ndtri(np.clip(u[:,:,:2],1.e-10,1.-1.e-10))*np.sqrt(np.maximum(0.,sigma*sigma-var))[None,:,None]
    return add_rutherford(u,regular,a,rate,beta2,sigma)


@lru_cache(maxsize=256)
def strata_nodes(dimension, exponent, seed):
    return qmc.Sobol(d=dimension,scramble=True,seed=seed).random_base2(exponent)


@njit(cache=True)
def exact_marks(variates, gaussian, valid_counts, cumulative, a, beta2, sigma):
    output=gaussian.copy()
    for i in range(len(output)):
        for j in range(valid_counts[i]):
            s=min(len(sigma)-1,np.searchsorted(cumulative,variates[i,j,0],side='right'))
            angle=largest_angle(a,beta2[s],variates[i,j,1])
            direction=2.*np.pi*variates[i,j,2]
            output[i,s,0]+=angle*np.cos(direction)
            output[i,s,1]+=angle*np.sin(direction)
        for s in range(len(sigma)):
            output[i,s]/=max(1.e-12,sigma[s])
    return output


def stratified_increments(path,sigma,step,cut):
    """Integrate the hard-turn tail under its independent physical Poisson law."""
    from material import material

    water=material('electron')
    n=len(sigma)
    energy=water['energy_at'](1000.*path[9]-(np.arange(n)+.5)*step)
    a,rate,var,beta2=material_rates(energy,step,cut)
    expected=rate.sum()
    probabilities=(np.exp(-expected),expected*np.exp(-expected),float(poisson.sf(1,expected)))
    cumulative=np.cumsum(rate)/max(expected,1.e-300)
    scale=np.sqrt(np.maximum(0.,sigma*sigma-var))
    samples=[]
    weights=[]
    for stratum,probability in enumerate(probabilities):
        if probability<1.e-10:
            continue
        exponent=6 if stratum==0 else 5
        if stratum==2:
            q=strata_nodes(1,exponent,36123)[:,0]
            counts=np.asarray(poisson.isf(probability*(1.-q),expected),dtype=np.int64)
        else:
            counts=np.full(1<<exponent,stratum,dtype=np.int64)
        count=int(counts.max())
        uniforms=strata_nodes(2*n+3*count,exponent,48120+stratum)
        soft=ndtri(np.clip(uniforms[:,:2*n],1.e-12,1.-1.e-12)).reshape(-1,n,2)*scale[None,:,None]
        marks=uniforms[:,2*n:].reshape(len(counts),count,3)
        samples.append(exact_marks(marks,soft,counts,cumulative,a,beta2,sigma))
        weights.append(np.full(len(soft),probability/len(soft)))
    weights=np.concatenate(weights)
    return np.concatenate(samples), weights/weights.sum()
