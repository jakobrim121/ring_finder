"""Recover bright electron light with measured prompt timing along the track."""

import numpy as np

from simultaneous_turns import point
from visible_charge_comparison import added_ring


def supports(before, after, choice, *, preliminary=False):
    event = choice.event
    one,two = before['fractions']['prompt'],after['fractions']['prompt']
    shared = added_ring(one,two,choice.model.q,event.pmt_ids//100)
    if shared is None or shared['fresh_capped_pe']<2.*choice.minimum or shared['fresh_share']<.65:
        return False
    from wcte.counting import track_counting

    if shared['fresh_dominant_pmts']<track_counting.get().min_unique_pmts:
        return False
    cutoff = .90 if preliminary else .95
    if shared['weakest_retention']<cutoff:
        return False
    if preliminary:
        return True
    new=two[:,1+shared['index']]
    capped=choice.q*np.minimum(new,np.maximum(0.,one[:,0]-two[:,0]))
    modules=np.bincount(event.pmt_ids//100,weights=capped)
    return modules.sum()**2>=3.*(modules@modules)


def compare(choice, rows, particle):
    from annular_residual_search import fit_candidates
    from calibrated_receiver_review import interleaving,profile
    from receiver_dispersion import rescore
    from wide_residual_search import references

    if particle not in ('pion','proton'):
        return []
    event=choice.event
    lead=max(rows,key=lambda row:point(row,event))
    if (lead['count']!=2 or lead.get('visible_charge_credit') or lead.get('resolved_ring_credit')
            or lead.get('electron_turn_posterior') or lead.get('_shared_residual_group')):
        return []
    log_hits=np.log(max(2,len(choice.q)))
    base_score=point(lead,event)
    nearby=sorted((row for row in rows if row['count']==3 and point(row,event)>=base_score-2.*log_hits),
                  key=lambda row:-point(row,event))[:3]
    if not any(supports(lead,row,choice,preliminary=True) for row in nearby):
        return []
    rivals=[]
    for scene in references(choice,lead):
        if scene is lead:
            # The ordinary fit has already challenged the full illuminated
            # scene. Refit a competing diffuse field and a charged segment.
            continue
        fitted=list(fit_candidates(choice,scene,count=3,particles=('electron',),emission_intervals=True))
        for row in rescore(choice,fitted):
            if not supports(lead,row,choice):
                continue
            gain=point(row,event)-base_score
            charge=row['charge_by_module']-lead['charge_by_module']
            timing=row['joint_by_module']-lead['joint_by_module']-charge
            evidence=2.*(charge+choice.time_weight*timing)
            if charge.sum()>0. and timing.sum()>0. and gain>max(2.*log_hits,evidence.max()):
                rivals.append((gain,row))
    if not rivals:
        return []
    model=choice.model
    views=(interleaving(model),(model.active//100+model.active%100)%2)
    baseline=profile(choice,lead,views)
    for gain,row in sorted(rivals,key=lambda item:-item[0])[:2]:
        if min(profile(choice,row,views)-baseline+gain)>log_hits:
            return [row]
    return []
