"""Fit serial track geometry to PMT charge and absolute relative arrival times together."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize

from balanced_search import feasible
from chain_sources import paths
from elastic_changes import ElasticPath
from finite_chains import factory
from inelastic_path import InelasticPath
from light_competition import Template
from lineage_support import group_sections
from material import material
from physical_pulse import wavefront
from simultaneous_turns import nuisance, point
from source import raw
from timed_track_fit import interval_flight


def refit_stopped_recoil(choice, trial, chart, initial, soft, mode, emission_times, iterations):
    """Refit the observable prefix when the elastic recoil exhausts the track."""
    from shared_scoring import match_charge_shares
    from simultaneous_turns import fit_joint

    state, _, range_margin, _ = chart.full(initial)
    below_range = np.flatnonzero(range_margin < -1.e-6)
    if not len(below_range):
        return None
    end = int(below_range[0])
    if not end or not np.all(range_margin[end:] < -1.e-6):
        return None

    parts = trial['_transport'][0][:end]
    prefix = np.r_[state[:3 + 9 * end], state[-2:]]

    def elastic_prefix(model, seed):
        return ElasticPath(model, seed, chart.target)

    fit = fit_joint(choice, parts, prefix, soft, True, elastic_chart=elastic_prefix)
    if fit is None:
        return None
    repaired = refit(choice, fit, mode, emission_times=emission_times, material_chart=elastic_prefix,
                     iterations=iterations)
    if repaired is None or not repaired['count'] or repaired['count'] != trial['count']:
        return None
    cap = np.minimum(choice.q, 2.)
    before = trial['fractions']['prompt'][:, 1:]
    after = repaired['fractions']['prompt']
    new, old, _ = match_charge_shares(after, before.T, choice.q)
    if np.any(cap @ np.minimum(before[:, old], after[:, 1 + new]) < .90 * (cap @ before[:, old])):
        return None
    return dict(repaired, label='stopped_recoil_' + repaired['label'])


def refit(choice, trial, mode, *, emission_times=False, material_chart=None, iterations=None, model_factory=factory):
    parts, params = trial['_transport']
    x0 = np.asarray(params)
    other = nuisance(trial)
    if other is None:
        return None
    soft, soft_time, soft_tg, soft_ag, limits, extra_dim, detached, shapes = other
    m = model_factory(choice.event, choice.model.bg, parts, 4)
    t = trial['_template']
    edge = 1+2*len(parts)
    if t.shapes.shape[0] < edge:
        return None
    if material_chart is not None:
        chart = material_chart(m, x0)
    elif mode == 'inelastic':
        chart = InelasticPath(m,x0)
    else:
        if len(set(parts)) != 1:
            return None
        chart = ElasticPath(m,x0,material('proton')['mass'] if mode == 'hydrogen' else None)
    start = np.r_[chart.initial,trial['clocks'][0]]
    lower,upper = np.vstack([chart.bounds,[start[-1]-4.,start[-1]+4.]]).T
    # Absolute nuisance arrival times are inherited from the same detector fit.
    soft_abs = soft_time+np.asarray(trial['clocks'])[t.time_groups[edge-1:]]
    selection = choice.selection
    weights = choice.receiver_weights
    if weights is not None:
        from predictive_score import log_probabilities
    proxy = SimpleNamespace(pmt_positions_mm=m.pos)
    initial_x = chart.full(chart.initial)[0]
    if not feasible(m,initial_x) or m.hardware_margin(initial_x)<=1.e-6:
        return None
    stored = None
    if emission_times:
        from transport_time_moments import evaluate as arrival_moments

    def evaluate(z, order=4, final=False):
        nonlocal stored
        if not final and stored is not None and np.array_equal(z,stored[0]):
            return stored[1:]
        x,J,_,_=chart.full(z[:-1])
        geom = paths(x[:-2])
        gain,sky = np.exp(x[-2:])
        clock = z[-1]
        dclock = np.zeros(len(z))
        dclock[-1] = 1.
        derivatives=[]
        rates=[];times=[]
        for (p,mapping),species in zip(geom,parts):
            if emission_times and not final:
                vals,jac,tt,dt,flight,df = arrival_moments(m.pos,m.normals,p,species,order)
            else:
                vals,jac = raw(m.pos,m.normals,p,order,False,species)
            length=1000.*p[9]*p[10]
            field=gain*length*vals
            rates.extend(field)
            if final:
                tt,_,flight,_=wavefront(m.pos,m.normals,p,species,order=8,spread=True)
                times.extend(tt+clock)
            else:
                if emission_times:
                    times.extend(tt+clock)
                else:
                    tt,dt,flight,df=interval_flight(proxy,p,species)
                    times.extend([tt+clock,tt+clock])
                D=mapping@J[:-2]
                dloglen=D[9]/p[9]+D[10]/p[10]+J[-2]
                derivatives.append((gain*length,jac,D,dloglen,dt,dclock.copy()))
                dclock[:-1]+=df@D
            clock+=flight
        field=np.column_stack([sky*m.bg,*rates,soft])
        arrivals=np.column_stack([*times,soft_abs])
        joint,dm,dt=selection.score(field,arrivals)
        if weights is None:
            charge,neg=m.obs.score(field.sum(1),m.ix)
        else:
            by_receiver,neg=log_probabilities(m.obs,field.sum(1),m.ix)
            charge=weights@by_receiver
            neg=weights*neg
            joint=weights*joint
            dm=weights[:,None]*dm
            dt=weights[:,None]*dt
        value=(1.-choice.time_weight)*charge+choice.time_weight*joint.sum()
        if final:
            return value,field,np.column_stack(times)-z[-1],x,geom
        adj=choice.time_weight*dm-(1.-choice.time_weight)*neg[:,None]
        grad=np.zeros(len(z))
        grad[:-1]+=J[-1]*(adj[:,0]@field[:,0])
        for h,(strength,jac,D,dlen,tj,dc) in enumerate(derivatives):
            i=1+2*h
            local=adj[:,i]@jac[0]+adj[:,i+1]@jac[1]
            grad[:-1]+=strength*(local@D)+(adj[:,i]@field[:,i]+adj[:,i+1]@field[:,i+1])*dlen
            if emission_times:
                ts=choice.time_weight*dt[:,i-1:i+1].T
                grad[:-1]+=np.einsum('ij,ijk->k',ts,tj)@D
            else:
                ts=choice.time_weight*(dt[:,i-1]+dt[:,i])
                grad[:-1]+=(ts@tj)@D
            grad+=ts.sum()*dc
        stored=z.copy(), -value/m.total, -grad/m.total
        return stored[1:]

    def inequalities(z):
        x,J,slack,_=chart.full(z[:-1])
        return np.r_[m.inequality(x),slack]
    def d_inequalities(z):
        x,J,_,constraint=chart.full(z[:-1])
        return np.pad(np.vstack([m.inequality_jacobian(x)@J,constraint]),((0,0),(0,1)))
    # The starting pose may violate a constraint added by the material chart.
    optimum=None
    first=np.inf
    def save(z):
        nonlocal first,optimum
        if not np.all(inequalities(z) >= -1.e-6):
            return
        value=evaluate(z)[0]
        if np.isfinite(value) and value<first:
            first=value;optimum=z.copy()
    save(start)
    options = dict(maxiter=48,ftol=3.e-8) if material_chart is not None else dict(maxiter=24,ftol=2.e-7)
    if iterations is not None:
        options['maxiter'] = iterations
    sol=minimize(evaluate,start,jac=True,method='SLSQP',bounds=list(zip(lower,upper)),
                 constraints=[dict(type='ineq',fun=inequalities,jac=d_inequalities)],callback=save,
                 options=options)
    save(sol.x)
    if optimum is None:
        if material_chart is None and type(chart) is ElasticPath and weights is None and model_factory is factory:
            return refit_stopped_recoil(choice, trial, chart, chart.initial, other, mode, emission_times, iterations)
        return None
    val,field,centers,theta,geom=evaluate(optimum,12,True)
    high,field,centers,theta,geom=evaluate(optimum,24,True)
    if not np.isfinite(high) or abs(val-high)>.08 or m.hardware_margin(theta)<=1.e-6:
        return None
    mass=field.sum(0)
    kept=tuple(tuple(edge+i for i in g) for g in detached)
    cores=tuple((1+2*i,) for i in range(len(parts)))+kept
    basis=field.T/np.maximum(mass[:,None],1.e-300)
    basis[edge:]=shapes
    dim=len(chart.initial)-1
    tmpl=Template('timed_'+mode, basis,np.column_stack([centers,soft_time]),mass,cores,
                  np.r_[np.zeros(edge-1,int),1+soft_tg],dim+extra_dim,limits,
                  np.r_[0,np.ones(edge-1,int),2+soft_ag])
    fit_options={}
    if emission_times or material_chart is not None:
        old_clocks = np.asarray(trial['clocks'])
        fit_options['initial_clocks'] = np.r_[optimum[-1], old_clocks[np.unique(t.time_groups[edge-1:])]]
    fit=choice.fit(tmpl,iterations=24,**fit_options)
    if fit is None:
        return None
    support=[s['gate_pmt_support'] for s in fit['neighborhoods']]
    groups=group_sections([p for p,_ in geom],support[:len(parts)])
    out=tuple(tuple(1+2*i for i in g) for g in groups)+kept
    if not out:
        return None
    if out!=cores:
        fit=choice.fit(replace(tmpl,core_groups=out),iterations=22,**fit_options)
        if fit is None:
            return None
    ids=[i for i,row in enumerate(fit['neighborhoods']) if row['gate_pmt_support']>=choice.minimum]
    fit['neighborhoods']=[fit['neighborhoods'][i] for i in ids]
    fit['count']=len(ids)
    for name,f in fit['fractions'].items():
        a=f[:,1+np.array(ids,dtype=int)]
        fit['fractions'][name]=np.column_stack([1.-a.sum(1),a])
    fit.update(label=tmpl.label+'_'+str(len(parts)),_transport=(parts,theta),particles=parts,
               parameters=theta,order=12,_kept=tuple(out[j] for j in ids),_hard_dimension=dim)
    if emission_times:
        fit['label']='emission_time_'+fit['label']
    return fit


def compare(choice, trials):
    bank={}
    for t in trials:
        if '_transport' not in t or not t.get('time_fit') or not t['count']:
            continue
        pieces=t['_transport'][0]
        if len(pieces)>3 or nuisance(t) is None:
            continue
        # A single rough optical cone is not a tabulated hard track plus its tail.
        if len(t['_template'].shapes)<1+2*len(pieces):
            continue
        k=t['count']
        if k not in bank or point(t,choice.event)>point(bank[k],choice.event):
            bank[k]=t
    results=[]
    for trial in bank.values():
        parts=trial['_transport'][0]
        modes=['inelastic']
        if len(parts)>1 and len(set(parts))==1:
            modes.extend(['oxygen','hydrogen'])
        for mode in modes:
            suggestion=refit(choice,trial,mode)
            if suggestion is not None:
                results.append(suggestion)
    return results
