"""Evaluate the charge/first-pulse profile and its small grouped parameter gradient."""
import math
import numpy as np
from numba import njit
from scipy.special import ndtr

from gated_photon_time import series


# Expand the normal density and its integral about the nearest tabulated z.
# At a grid spacing of 1/32 the fifth-order term is sufficient for double
# precision in the body of the distribution. Use libm directly in the tails.
_grid = np.arange(257, dtype=float) / 32.
_pdf = np.exp(-.5 * _grid**2) / np.sqrt(2.*np.pi)
_tail = ndtr(-_grid)


def normal_coefficients(grid):
    c1 = -grid
    c2 = (-grid*c1-1.)/2.
    c3 = (-grid*c2-c1)/3.
    c4 = (-grid*c3-c2)/4.
    c5 = (-grid*c4-c3)/5.
    c6 = (-grid*c5-c4)/6.
    return np.column_stack((c1, c2, c3, c4, c5, c6, c1/2., c2/3., c3/4., c4/5., c5/6., c6/7.))


_COEFFICIENTS = normal_coefficients(_grid)


@njit(cache=True, inline="always")
def normal(z):
    v = abs(z)
    if v >= 8.:
        return math.exp(-.5*z*z)/math.sqrt(2.*math.pi), .5*math.erfc(z/math.sqrt(2.))
    index = int(v*32. + .5)
    a = index/32.
    h = v-a
    # The density and integral use the same Taylor coefficients at each bin.
    c1,c2,c3,c4,c5,c6,i1,i2,i3,i4,i5,i6 = _COEFFICIENTS[index]
    density = _pdf[index]*(1.+h*(c1+h*(c2+h*(c3+h*(c4+h*(c5+h*c6))))))
    integral = i4 + h*(i5 + h*i6)
    integral = 1. + h*(i1 + h*(i2 + h*(i3 + h*integral)))
    tail = _tail[index] - _pdf[index]*h*integral
    return density, tail if z>=0. else 1.-tail


@njit(cache=True, inline="always")
def pulse(dt, inv1, inv2):
    z1 = dt*inv1
    z2 = (dt-1.5)*inv2
    f1,b1 = normal(z1)
    f2,b2 = normal(z2)
    f1 *= .84*inv1
    f2 *= .16*inv2
    return f1+f2, .84*b1+.16*b2, f1*z1*inv1+f2*z2*inv2


@njit(cache=True, inline="always")
def no_pulse(total, lo, hi, r, delta):
    zero = math.exp(-total)
    ehi = zero if hi == 0. else math.exp(hi-total)
    elo = 1. if lo == total else math.exp(lo-total)
    mlo = math.exp(r*lo-total)
    mhi = zero if hi == 0. else math.exp(r*hi-total)
    correction = delta*(lo*lo-hi*hi)*zero
    selected_hi = -math.expm1((r-1.)*hi)*ehi
    missing = -math.expm1(min(0.,lo-total))+mlo+selected_hi+correction
    selected = -math.expm1((r-1.)*lo)*elo-selected_hi-correction
    slope_lo = elo-r*mlo-2.*delta*lo*zero
    slope_hi = ehi-r*mhi-2.*delta*hi*zero
    return max(missing,1.e-300), selected, slope_lo, slope_hi


@njit(cache=True)
def profiled(x, shapes, centers, ag, tg, n_amp, hit, times, low, high, inv1, inv2,
             offsets, coeff, r, p2, weight):
    nr,k = shapes.shape
    grad = np.zeros(len(x))
    joint_values = np.empty(nr)
    objective = 0.
    uniform = 1./(high-low)
    delta = .5*(p2-r*r)
    a,b,da,db,rates = (np.empty(k),np.empty(k),np.empty(k),np.empty(k),np.empty(k))
    for i in range(nr):
        index = hit[i]
        recorded = index >= 0
        a[0] = uniform if recorded else 1.
        b[0] = (high-times[index])*uniform if recorded else 0.
        rates[0] = shapes[i,0]*x[ag[0]]
        first = rates[0]*a[0]
        after = rates[0]*b[0]
        total = rates[0]
        for j in range(1,k):
            # A zero template entry contributes neither rate nor a derivative
            # with respect to its amplitude or emission clock.
            if shapes[i,j] == 0.:
                continue
            rates[j] = shapes[i,j]*x[ag[j]]
            total += rates[j]
            t = centers[i,j-1]+x[n_amp+tg[j-1]]
            if recorded:
                a[j],b[j],da[j] = pulse(times[index]-t,inv1[i],inv2[i])
                db[j] = a[j]
            else:
                da[j],a[j],_ = pulse(low-t,inv1[i],inv2[i])
                db[j],b[j],_ = pulse(high-t,inv1[i],inv2[i])
            first += rates[j]*a[j]
            after += rates[j]*b[j]
        if recorded:
            begin, end = offsets[index],offsets[index+1]
            ls, slope_b = series(after,coeff,begin,end,1)
            slope_a = 1./max(first,1.e-300)
            base = -1.
            joint = -total+math.log(max(first,1.e-300))+ls
            ls, slope = series(total,coeff,begin,end,0)
            charge = -total+ls
            charge_slope = slope-1.
        else:
            missing,selected,sl,sh = no_pulse(total,first,after,r,delta)
            slope_a,slope_b,base = -sl/missing,sh/missing,selected/missing
            joint = math.log(missing)
            corr = delta*total*total*math.exp(-r*total)
            charge = -(1.-r)*total+math.log1p(corr)
            charge_slope = -(1.-r)+delta*(2.*total-r*total*total)*math.exp(-r*total)/(1.+corr)
        objective += (1.-weight)*charge+weight*joint
        joint_values[i] = joint
        for j in range(k):
            if shapes[i,j] == 0.:
                continue
            grad[ag[j]] += shapes[i,j]*((1.-weight)*charge_slope+weight*(base+slope_a*a[j]+slope_b*b[j]))
            if j:
                grad[n_amp+tg[j-1]] += weight*rates[j]*(slope_a*da[j]+slope_b*db[j])
    return objective,grad,joint_values


@njit(cache=True)
def orientation_scores(profiles, rates, centers, hit, times, low, high, inv1, inv2, offsets, coeff, r, p2, weight):
    """Reuse the other sources' intensity and the new source's wavefront at every orientation."""
    out=np.zeros(len(profiles))
    k=rates.shape[1]
    uniform=1./(high-low)
    delta=.5*(p2-r*r)
    for i,idx in enumerate(hit):
        total=rates[i,0]
        first=total*(uniform if idx>=0 else 1.)
        later=total*((high-times[idx])*uniform if idx>=0 else 0.)
        a,b=0.,0.
        for j in range(1,k):
            t=centers[i,j-1]
            if idx>=0:
                a,b,_=pulse(times[idx]-t,inv1[i],inv2[i])
            else:
                a=pulse(low-t,inv1[i],inv2[i])[1]
                b=pulse(high-t,inv1[i],inv2[i])[1]
            if j<k-1:
                amp=rates[i,j]
                total+=amp
                first+=amp*a
                later+=amp*b
        for h in range(len(profiles)):
            amp=profiles[h,i]
            mu=total+amp
            u=first+amp*a
            v=later+amp*b
            if idx>=0:
                begin,end=offsets[idx],offsets[idx+1]
                charge=-mu+series(mu,coeff,begin,end,0,False)[0]
                joint=-mu+math.log(max(u,1.e-300))+series(v,coeff,begin,end,1,False)[0]
            else:
                joint=math.log(no_pulse(mu,u,v,r,delta)[0])
                charge=-(1.-r)*mu+math.log1p(delta*mu*mu*math.exp(-r*mu))
            out[h]+=(1.-weight)*charge+weight*joint
    return out


def measurement(selection):
    if not hasattr(selection,"_pulse_inputs"):
        obs=selection.obs
        selection._pulse_inputs=(selection.hit,selection.time,*selection.gate,1./selection.width,
                                 1./np.sqrt(selection.width**2+9.),obs.offsets,obs.coefficients,obs.r,obs.p2)
    return selection._pulse_inputs
