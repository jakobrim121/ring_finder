"""Compute just the prompt observables used by the analytic track comparison."""
from dataclasses import replace
import numpy as np
from predictive_score import log_probabilities
from prompt_ownership import ownership


def result(choice,t,amplitudes,rates,centers,clocks,evaluations,joint,coverage):
    m=choice.model;s=choice.selection
    groups=t.core_groups
    masks=np.array([sum(1<<int(c) for c in g) for g in groups],dtype=np.int64)
    fractions,present=ownership(s.time,s.gate,rates[m.ix],centers[m.ix],s.width[m.ix],
                                m.obs.offsets,m.obs.coefficients,masks)
    parts=np.column_stack([fractions[:,list(g)].sum(1) for g in groups])
    shares=np.column_stack([1.-parts.sum(1),parts])
    # This route is selected only for one digit per PMT. Consequently
    # the expected number of distinct hit PMTs is the sum of presence probabilities.
    measured=[dict(gate_pmt_support=float(p.sum())) for p in present.T]
    q=log_probabilities(m.obs,rates.sum(1),m.ix)[0]
    if joint is None:joint=s.score(rates,centers)[0]
    if choice.receiver_weights is not None:
        q=q*choice.receiver_weights
        joint=joint*choice.receiver_weights
    info=dict(label=t.label,count=len(groups),dimension=t.dimensions,joint=float(joint.sum()),charge=float(q.sum()),
              time_fit=True,evals=evaluations,neighborhoods=measured,fractions={'prompt':shares},
              joint_by_module=np.bincount(choice.modules,weights=joint),
              charge_by_module=np.bincount(choice.modules,weights=q),ring_amplitudes=rates.sum(0),clocks=clocks,
              _rates=rates,_template=replace(t,intensity_groups=amplitudes))
    if coverage:
        info['modeled_charge_share']=1.-fractions[:,0]
        counted={idx for g in groups for idx in g}
        extra=sorted(set(range(1,rates.shape[1]))-counted)
        info['uncounted_source_share']=fractions[:,extra].sum(1)
    return info
