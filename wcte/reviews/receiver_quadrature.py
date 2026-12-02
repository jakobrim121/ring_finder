"""Positive quadrature on unhit PMTs for an intermediate geometry search."""
from copy import copy
import numpy as np
from scipy.optimize import nnls
from predictive_score import log_probabilities


def rule(model):
    active=model.active
    hit=np.zeros(len(active),bool);hit[model.ix]=True
    # The weight of every observed pulse is exactly one. Reproduce the first
    # and second spatial moments of the remaining tubes separately per mPMT.
    mask=hit.copy();mass=hit.astype(float)
    slot=active//100
    for m in np.unique(slot):
        ix=np.flatnonzero((slot==m)&~hit)
        if len(ix)<=7:
            mask[ix]=True;mass[ix]=1.;continue
        xyz=model.pos[ix]
        u,s,v=np.linalg.svd(xyz-xyz.mean(0),full_matrices=False)
        a,b=u[:,:2].T
        basis=np.vstack([np.ones(len(ix)),a,b,a*a,a*b,b*b])
        try:
            weights,error=nnls(basis,basis.sum(1),maxiter=128)
        except RuntimeError:
            mask[ix]=True;mass[ix]=1.;continue
        if error>1.e-6:
            mask[ix]=True;mass[ix]=1.;continue
        mask[ix]=weights>1.e-9
        mass[ix]=weights
    indices=np.flatnonzero(mask)
    return indices,mass[indices],np.searchsorted(indices,model.ix)


class Weighted:
    def __init__(self,obs,weights,indices):
        self.weights=weights
        self.original=getattr(obs,'original',obs)
        self.offset=obs.offset[indices] if hasattr(obs,'offset') else 0.

    def score(self,mu,ix):
        ll,der=log_probabilities(self.original,mu+self.offset,ix)
        return self.weights@ll,self.weights*der

    def __getattr__(self,key):
        return getattr(self.original,key)


class Corrected:
    """Match the full likelihood and its gradient at the proposal origin."""
    def __init__(self,model,start,full):
        self.model=model
        self.start=start
        init=model(start,True)
        self.delta=full['objective']-init['objective']
        self.slope=full['gradient']-init['gradient']

    def __getattr__(self,key):
        return getattr(self.model,key)

    def __call__(self,x,detail=False):
        state=self.model(x,True)
        value=state['objective']+self.delta+self.slope@(x-self.start)
        gradient=state['gradient']+self.slope
        if detail:return dict(state,objective=value,gradient=gradient)
        return value,gradient


def prepare(model,start,cache):
    from bare_model import Model
    if type(model).__call__ is not Model.__call__ or model.order<4:
        return None
    # Identical event survey/ordering for every charged hypothesis in this fit.
    key=(id(model.pos),id(model.normals),model.ix.tobytes())
    if key not in cache:
        indices,mass,hit=rule(model)
        cache[key]=indices,mass,hit,model.pos[indices],model.normals[indices],model.active[indices]
    indices,mass,hit,positions,normals,active=cache[key]
    orig=model(start,True)
    coarse=copy(model);coarse.order=min(4,model.order)
    coarse.pos=positions;coarse.normals=normals;coarse.active=active
    coarse.bg=model.bg[indices];coarse.ix=hit
    coarse.primary_cache=None;coarse.last=None
    coarse.obs=Weighted(model.obs,mass,indices)
    return Corrected(coarse,start,orig)
