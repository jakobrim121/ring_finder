"""Choose a charge partition by maximizing posterior expected equal-ring Dice overlap."""
import numpy as np
from numba import njit
from scipy.special import bdtr


@njit(cache=True)
def settle(counts, weights, probability, gains, assignment, sequence):
    k=probability.shape[1]
    true=np.zeros(k);pred=np.zeros(k);overlap=np.zeros(k)
    for i,n in enumerate(counts):
        w=weights[i]/n
        for j in range(k):
            true[j]+=weights[i]*probability[i,j]
            pred[j]+=w*assignment[i,j]
            for b in range(assignment[i,j]):
                overlap[j]+=w*gains[i,j,b]
    for cycle in range(20):
        changes=0
        for i in sequence:
            n=counts[i];w=weights[i]/n
            before=assignment[i].copy()
            for j in range(k):
                pred[j]-=w*before[j]
                for b in range(before[j]):
                    overlap[j]-=w*gains[i,j,b]
                assignment[i,j]=0
            # A PE left in the background has zero expected ring score.
            for photon in range(n):
                biggest=1.e-14;selected=-1
                for j in range(k):
                    den=true[j]+pred[j]
                    if den<=1.e-14:continue
                    share=gains[i,j,assignment[i,j]]
                    improvement=2.*w*(share-overlap[j]/den)/(den+w)
                    if improvement>biggest:
                        biggest=improvement;selected=j
                if selected<0:break
                j=selected
                overlap[j]+=w*gains[i,j,assignment[i,j]]
                pred[j]+=w;assignment[i,j]+=1
            if np.any(before!=assignment[i]):
                changes+=1
        if changes==0:break
    return assignment


def partition(fractions,counts,weights,ids):
    from photon_partition import allocate
    f=np.asarray(fractions)
    if f.shape[1]<2 or not len(f):return f.copy()
    counts=np.asarray(counts,int)
    p=np.clip(f[:,1:],0.,1.)
    use=counts>0
    if not np.all(use):
        out=np.zeros_like(f);out[:,0]=1.
        if np.any(use):out[use]=partition(f[use],counts[use],weights[use],ids[use])
        return out
    maxpe=int(np.max(counts))
    # Use the binomial tail for each integer allocation, conditional on the
    # reconstructed total PE. True charge from shared PMTs remains fractional.
    gains=np.zeros((*p.shape,maxpe))
    old=allocate(f,counts)
    assignment=np.floor(old[:,1:]*counts[:,None]+1.e-10).astype(np.int64)
    for n in np.unique(counts):
        rows=counts==n
        gains[rows,:,:n]=1.-bdtr(np.arange(n)[None,None,:],int(n),p[rows,:,None])
    index=np.argsort(ids,kind='stable')
    assigned=settle(counts,weights,p,gains,assignment,index)/counts[:,None]
    return np.column_stack([1.-assigned.sum(1),assigned])
