"""Compare adjacent multiplicities by predicting interleaved photocathodes."""

import numpy as np
from scipy.optimize import minimize


def interleaving(model):
    module=model.active//100
    folds=np.empty(len(module),dtype=int)
    for label in np.unique(module):
        hit=np.flatnonzero(module==label)
        distance=np.linalg.norm(model.pos[hit,None]-model.pos[hit][None],axis=2)
        np.fill_diagonal(distance,np.inf)
        unused=np.ones(len(hit),dtype=bool)
        for turn in range(len(hit)//2):
            a,b=np.unravel_index(distance.argmin(),distance.shape)
            side=(turn+label)%2
            folds[hit[[a,b]]]=side,1-side
            unused[[a,b]]=False
            distance[[a,b],:]=np.inf
            distance[:,[a,b]]=np.inf
        folds[hit[unused]]=label%2
    return folds


def module_likelihood_difference(choice, original, alternate):
    """Return charge, conditional time, and weighted deviance by mPMT."""
    charge = alternate['charge_by_module'] - original['charge_by_module']
    timing = alternate['joint_by_module'] - original['joint_by_module'] - charge
    return charge, timing, 2. * (charge + choice.time_weight * timing)


def photocathode_forecast(choice, original, alternate, gain):
    """Transfer a full-data gain to two layouts of held-out photocathodes."""
    model = choice.model
    patterns = interleaving(model), (model.active // 100 + model.active % 100) % 2
    return gain + profile(choice, alternate, patterns) - profile(choice, original, patterns)


def profile(choice,row,patterns):
    from calibrated_pulse_profile import evaluate
    from receiver_dispersion import GAIN_CONCENTRATION,shifted_coefficients

    t=row['_template']
    rate=row['_rates']
    clock=np.asarray(row['clocks'])
    centers=t.center+clock[t.time_groups]
    s=choice.selection
    obs=s.obs
    k=GAIN_CONCENTRATION
    arguments=(s.time,*s.gate)
    calibration=(obs.offsets,shifted_coefficients(obs,k),obs.r,obs.p2,k,choice.time_weight)
    amplitude=np.bincount(t.intensity_groups,weights=rate.sum(0))
    bounds=[]
    for j,total in enumerate(amplitude):
        limit=t.limits.get(j,(0.,1.e6))
        lo,hi=(0.,limit) if np.isscalar(limit) else limit
        if total<=1.e-16 or lo==hi:
            bounds.append((0.,0.))
        else:
            bounds.append((np.log(np.clip(lo/total,1.e-7,1.)),np.log(max(1.,hi/total))))
    bounds.extend([(-4.,4.)]*len(clock))
    free=np.array([j for j,(lo,hi) in enumerate(bounds) if lo<hi],int)
    start=np.zeros(len(free))
    point=np.zeros(len(bounds))
    model=choice.model

    def evaluation(tubes):
        params=(rate[tubes],centers[tubes],t.intensity_groups,t.time_groups,len(amplitude),
                s.hit[tubes],*arguments,s.width[tubes],*calibration)

        def objective(v):
            point[free]=v
            return evaluate(point,*params)

        return objective

    def fit(objective):
        if not len(free):
            return start
        def scaled(z):
            value,gradient=objective(z)
            return -value/model.total,-gradient[free]/model.total
        fitted=minimize(scaled,start,jac=True,method='L-BFGS-B',bounds=[bounds[j] for j in free],
                        options=dict(maxiter=31,ftol=2.e-9,gtol=2.e-7,maxls=14))
        return fitted.x if np.isfinite(fitted.fun) and fitted.fun<=scaled(start)[0]+1.e-12 else start

    all_score=evaluation(slice(None))(start)[0]
    adjusted=[]
    for assignment in patterns:
        result=0.
        for side in (0,1):
            held=assignment==side
            trained=fit(evaluation(~held))
            result+=evaluation(held)(trained)[0]
        adjusted.append(2.*(result-all_score))
    return np.asarray(adjusted)


def compatible(lead,rival,event):
    from charge_time_merge import independently_illuminated
    from merged_charge_support import merge_assignments
    from visible_charge_comparison import added_ring
    from wcte.counting import track_counting

    raw=event.charges_pe
    cap=np.minimum(raw,2.)
    first=lead['fractions']['prompt']
    second=rival['fractions']['prompt']
    minimum=track_counting.get().min_track_pmts
    if rival['count']>lead['count']:
        # A charge-rich addition needs support from the measured charge as
        # well as the transfer of fitted pulse parameters.
        if np.sum(rival['charge_by_module']-lead['charge_by_module'])<=0.:
            return False
        added=added_ring(first,second,raw,event.pmt_ids//100)
        return (added is not None and added['fresh_capped_pe']>=minimum
                and added['weakest_retention']>=.90 and added['effective_modules']>=3.)
    if lead['count']==3:
        # A measured, separately transported reaction product needs a
        # physical competitor to surrender its assigned ring.
        if lead.get('branch_path') is not None or 'branch_' in lead['label']:
            return False
        disputed=added_ring(second,first,raw,event.pmt_ids//100)
        if disputed is None or disputed['fresh_capped_pe']>=2.*minimum:
            return False
    pool=1.-first[:,0]
    new=1.-second[:,0]
    coverage=.95 if lead['count']==3 else .90
    if 2.*(cap @ np.minimum(pool,new)) < coverage*(cap @ (pool+new)):
        return False
    if lead['count']==3:
        from expected_dice import partition
        from photon_partition import photon_numbers

        photons=photon_numbers(raw)
        first_pool,second_pool=(1.-partition(f,photons,cap,event.pmt_ids)[:,0] for f in (first,second))
        if 2.*(cap @ np.minimum(first_pool,second_pool)) < coverage*(cap @ (first_pool+second_pool)):
            return False
    assignments=merge_assignments(dict(charges=cap,fractions=first),second)
    pair,_=max(assignments,key=lambda a:min(a[1]))
    return not independently_illuminated(lead,pair,event,cap)


def preferred(rows,reports,selected,event):
    from coupled_model import Model
    from light_competition import Competition

    lead=rows[selected]
    count=lead['count']
    if (count not in (1,2,3) or not {'_template','_rates'}<=lead.keys()
            or lead.get('resolved_ring_credit') or lead.get('visible_charge_credit')
            or lead.get('electron_turn_posterior') or lead.get('_shared_residual_group')
            or lead.get('_timed_beam_delta')):
        return selected,None
    if lead['label'] in ('replaced_uncounted_prompt_pulse','near_wall_stopping_electron'):
        return selected,None
    score=reports[selected]['score']
    log_hits=np.log(max(len(event.pmt_ids),2))
    window=3.*log_hits
    nearby=[]
    for other in (count-1,count+1):
        if not 1<=other<=3:
            continue
        candidates=[j for j,r in enumerate(reports) if r['count']==other
                    and score-r['score']<=window and {'_template','_rates'}<=rows[j].keys()]
        nearby.extend(j for j in sorted(candidates,key=lambda j:-reports[j]['score'])[:2]
                      if compatible(lead,rows[j],event))
    if not nearby:
        return selected,None
    background=rows[0]['_template'].shapes[0]
    model=Model(event.pmt_ids,event.charges_pe,background,('muon',),4,2)
    choice=Competition(event,model,prompt=True,module_charge=True,primary_models={})
    choice.time_weight=.35
    patterns=(interleaving(model),(model.active%100+model.active//100)%2)
    reference=profile(choice,lead,patterns)
    best,notes=selected,None
    margin=0.
    for rival in nearby:
        transfer=profile(choice,rows[rival],patterns)
        evidence=transfer-reference+reports[rival]['score']-score
        improvement=float(evidence.min())
        if rows[rival]['count']>count and improvement<=.5*log_hits:
            continue
        if rows[rival]['count']==1 and evidence.sum()<=log_hits:
            continue
        if count==3 and improvement<=np.log(2.):
            continue
        if improvement>margin:
            best,margin=rival,improvement
            notes=dict(previous_count=count,native_score_gap=float(reports[rival]['score']-score),
                       validation_gain=evidence.tolist())
    return best,notes
