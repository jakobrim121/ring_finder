"""Score the photocathode pattern after integrating the total light of each mPMT."""

from functools import lru_cache

import numpy as np
from scipy.special import logsumexp,roots_legendre


@lru_cache(maxsize=3)
def rule(order):
    return roots_legendre(order)


def measure(choice,row,order=20):
    import receiver_dispersion
    from photon_partition import photon_numbers

    if receiver_dispersion._kernel is None:
        receiver_dispersion._kernel=receiver_dispersion.build()
    sel=choice.selection
    obs=sel.obs
    k=receiver_dispersion.GAIN_CONCENTRATION
    args=(sel.hit,sel.time,*sel.gate,sel.width,obs.offsets,receiver_dispersion.shifted_coefficients(obs,k),obs.r,obs.p2)
    template=row['_template']
    time=template.center+np.asarray(row['clocks'])[template.time_groups]
    rates=row['_rates']
    modules=choice.modules
    act=modules[choice.model.ix]
    n=1+modules.max()
    observed=np.bincount(act,minlength=n)>0
    pe=photon_numbers(choice.model.q)
    reference=np.maximum(1.,np.bincount(act,weights=pe,minlength=n))
    total=np.bincount(modules,weights=rates.sum(1),minlength=n)
    if np.any(total[observed]<=1.e-24):
        return None
    # Integrate with a log-uniform measure on the total predicted PE. A
    # module with no selected digit contributes no contrast after conditioning.
    width=1./np.sqrt(reference)
    grid=np.vstack([np.full(n,-17.),-7.*width,-3.5*width,-1.75*width,np.zeros(n),
                    1.75*width,3.5*width,7.*width,7.*width+2.])
    midpoint=.5*(grid[:-1]+grid[1:])
    span=.5*np.diff(grid,axis=0)
    nodes,weights=rule(order)
    log_mean=np.log(reference/np.maximum(1.e-24,total))
    samples=(midpoint[:,:,None]+span[:,:,None]*nodes+log_mean[None,:,None]).transpose(0,2,1).reshape(-1,n)
    weights=np.log(span[:,:,None]*weights).transpose(0,2,1).reshape(-1,n)
    charge,joint=np.empty_like(samples),np.empty_like(samples)
    for i,scale in enumerate(samples):
        q,j=receiver_dispersion._kernel(*args,rates*np.exp(scale[modules,None]),time,k)
        charge[i]=np.bincount(modules,weights=q,minlength=n)
        joint[i]=np.bincount(modules,weights=j,minlength=n)
    charge=logsumexp(charge+weights,axis=0)
    joint=logsumexp(joint+weights,axis=0)
    charge[~observed]=0.
    joint[~observed]=0.
    return charge,joint


def difference(choice, original, alternate):
    """Compare charge and joint log likelihood after conditioning on module totals."""
    before, after = measure(choice, original), measure(choice, alternate)
    if before is None or after is None:
        return None
    return np.subtract(after, before)


def supports_merge(choice,upper,lower,raw_gap):
    first=measure(choice,upper)
    second=measure(choice,lower)
    if first is None or second is None:
        return False
    real=choice.time_weight
    dq=second[0]-first[0]
    dj=second[1]-first[1]
    baseline_q=lower['charge_by_module']-upper['charge_by_module']
    baseline_j=lower['joint_by_module']-upper['joint_by_module']
    charge_and_time=2.*((1.-real)*dq+real*dj)
    penalty=2.*((1.-real)*baseline_q+real*baseline_j).sum()-raw_gap
    if ((dj-dq).sum()<=0. or charge_and_time.sum()-charge_and_time.max(initial=0.)-penalty
            <= np.log(max(2,len(choice.q)))):
        return False
    for original,model in ((first,upper),(second,lower)):
        check=measure(choice,model,32)
        if check is None or not np.allclose(original,check,rtol=3.e-7,atol=1.5e-5):
            return False
    return True
