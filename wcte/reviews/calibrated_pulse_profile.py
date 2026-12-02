"""Differentiate the marginalized receiver likelihood over shared amplitudes and clocks."""

import math

import numpy as np
from numba import njit

from gated_photon_time import series,wavefront


@njit(cache=True,inline='always')
def marginal_miss(total, first, later, miss, correction, concentration):
    factor=1./(1.+total/concentration)
    zero=-concentration*math.log1p(total/concentration)
    second=(1.+1./concentration)*factor**2*math.exp(zero)
    d_second=-(1.+2./concentration)*factor*second
    log_first=-concentration*math.log1p(max(0.,total-first)/concentration)
    log_later=-concentration*math.log1p(max(0.,total-later)/concentration)
    miss_first=-concentration*math.log1p((total-miss*first)/concentration)
    miss_later=-concentration*math.log1p((total-miss*later)/concentration)
    d_first=math.exp(log_first)/(1.+(total-first)/concentration)
    d_later=math.exp(log_later)/(1.+(total-later)/concentration)
    d_miss_first=math.exp(miss_first)/(1.+(total-miss*first)/concentration)
    d_miss_later=math.exp(miss_later)/(1.+(total-miss*later)/concentration)
    shape=correction*(first**2-later**2)
    joint=max(1.e-300,-math.expm1(log_first)+math.exp(miss_first)
              -math.exp(log_later)*math.expm1(miss_later-log_later)+shape*second)
    d_total=(d_first-d_miss_first-d_later+d_miss_later+shape*d_second)/joint
    d_low=(-d_first+miss*d_miss_first+2.*correction*first*second)/joint
    d_high=(d_later-miss*d_miss_later-2.*correction*later*second)/joint
    miss_prob=math.exp(-concentration*math.log1p((1.-miss)*total/concentration))
    charge=max(1.e-300,miss_prob+correction*total**2*second)
    d_charge=(-(1.-miss)*miss_prob/(1.+(1.-miss)*total/concentration)
              +correction*(2.*total*second+total**2*d_second))/charge
    return math.log(charge),math.log(joint),d_charge,d_total,d_low,d_high


@njit(cache=True,inline='always')
def marginal_hit(total, first, later, offsets, coefficients, hit, concentration):
    factor=1./(1.+total/concentration)
    zero=-concentration*math.log1p(total/concentration)
    lo,hi=offsets[hit],offsets[hit+1]
    ls,slope=series(total*factor,coefficients,lo,hi,0)
    charge=zero+ls
    d_charge=-factor+slope*factor**2
    ls,slope=series(later*factor,coefficients,lo,hi,1)
    joint=zero+math.log(max(first*factor,1.e-300))+ls
    d_total=-factor-(factor+later*factor**2*slope)/concentration
    return charge,joint,d_charge,d_total,1./max(first,1.e-300),slope*factor


@njit(cache=True)
def evaluate(x, rates, centers, intensity, clocks, n_amp, hit, times, low, high, width,
             offsets, coefficients, missed_one, missed_two, concentration, time_weight):
    count=rates.shape[1]
    value=0.
    gradient=np.zeros(len(x))
    intensity_scale=np.exp(x[:n_amp])
    uniform=1./(high-low)
    correction=.5*(missed_two-missed_one**2)
    a=np.empty(count)
    b=np.empty(count)
    da=np.empty(count)
    db=np.empty(count)
    amount=np.empty(count)
    for i,index in enumerate(hit):
        observed=index>=0
        a[0]=uniform if observed else 1.
        b[0]=(high-times[index])*uniform if observed else 0.
        amount[0]=rates[i,0]*intensity_scale[intensity[0]]
        first,later,total=amount[0]*a[0],amount[0]*b[0],amount[0]
        for col in range(1,count):
            amount[col]=rates[i,col]*intensity_scale[intensity[col]]
            if amount[col]==0.:
                continue
            center=centers[i,col-1]+x[n_amp+clocks[col-1]]
            if observed:
                a[col],b[col],da[col]=wavefront(times[index]-center,width[i])
                db[col]=a[col]
            else:
                da[col],a[col],_=wavefront(low-center,width[i])
                db[col],b[col],_=wavefront(high-center,width[i])
            first+=a[col]*amount[col]
            later+=b[col]*amount[col]
            total+=amount[col]
        if observed:
            charge,joint,g,base,df,dl=marginal_hit(total,first,later,offsets,coefficients,index,concentration)
        else:
            charge,joint,g,base,df,dl=marginal_miss(total,first,later,missed_one,correction,concentration)
        value+=(1.-time_weight)*charge+time_weight*joint
        common=(1.-time_weight)*g+time_weight*base
        df*=time_weight
        dl*=time_weight
        for col in range(count):
            if amount[col]!=0.:
                gradient[intensity[col]]+=amount[col]*(common+df*a[col]+dl*b[col])
                if col:
                    gradient[n_amp+clocks[col-1]]+=amount[col]*(df*da[col]+dl*db[col])
    return value,gradient
