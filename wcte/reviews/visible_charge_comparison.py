"""Measure the separately explained light in a proposed additional ring."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def added_ring(before, after, charge, modules):
    """Match the retained rings and quantify background light captured by the remainder."""
    if before.shape[1] < 2 or after.shape[1] != before.shape[1]+1:
        return None
    cap=np.minimum(charge,2.)
    former=before[:,1:]
    proposed=after[:,1:]
    both=np.einsum('ijk,i->jk',np.minimum(former[:,:,None],proposed[:,None,:]),cap)
    former_mass=cap @ former
    proposed_mass=cap @ proposed
    score=2.*both/np.maximum(former_mass[:,None]+proposed_mass,1.e-30)
    i,j=linear_sum_assignment(-score)
    new_index,=np.setdiff1d(np.arange(proposed.shape[1]),j)
    retained=np.divide(both[i,j],np.maximum(former_mass[i],1.e-30))
    extra=proposed[:,new_index]
    fresh=np.minimum(extra,np.maximum(0.,before[:,0]-after[:,0]))
    new_mass=float(cap @ extra)
    raw=float(charge @ fresh)
    included=float(cap @ fresh)
    module_pe=np.bincount(modules,weights=charge*fresh)
    effective=raw**2/max(1.e-30,float(module_pe @ module_pe))
    return dict(index=int(new_index), weakest_retention=float(retained.min()),
                old_ring_dice=score[i,j].tolist(), fresh_share=float(included/max(1.e-30,new_mass)),
                new_capped_pe=new_mass, fresh_capped_pe=included, fresh_raw_pe=raw,
                effective_modules=effective, fresh_dominant_pmts=int(np.count_nonzero(fresh>=.5)))


def qualified(evidence, support, minimum=15.):
    """Require a distributed additional source while keeping the existing light."""
    return (evidence['weakest_retention']>=.75 and evidence['fresh_share']>=.75
            and evidence['effective_modules']>=3. and support>=2.*minimum
            and evidence['fresh_capped_pe']>=minimum)


def score_credit(evidence, minimum=15.):
    """Increase the relative cost of leaving independently resolved PE unexplained."""
    return 2.*np.log(max(1.,evidence['fresh_raw_pe']/minimum))
