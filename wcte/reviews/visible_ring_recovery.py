"""Prefer a separately resolved trajectory when its overlooked light is substantial."""

import numpy as np

from simultaneous_turns import point
from visible_charge_comparison import added_ring, qualified, score_credit


def finite_core(candidate, index):
    template=candidate.get('_template')
    if template is None:
        return False
    groups=candidate.get('_kept',template.core_groups)
    if len(groups)!=candidate['count']:
        return False
    columns=set(groups[index])
    if columns.intersection(candidate.get('_charged_track_columns', ())):
        return True
    if columns.intersection(candidate.get('_ridge_paths',{})):
        return True
    track=candidate.get('_transport')
    if track is not None and any(c in columns for c in range(1,1+2*len(track[0]),2)):
        return True
    return 'branch_path' in candidate and len(template.amplitudes)-2 in columns


def compare(choice, records, leader_index, partition):
    """Rescore only a near competitor with a verified extra finite core."""
    leader=records[leader_index]
    if not leader['count']:
        return records
    baseline=point(leader,choice.event)
    minimum=choice.minimum
    charge=choice.model.q
    modules=choice.event.pmt_ids//100
    before=leader['fractions']['prompt']
    # An event cannot supply more recovered charge than its measured total.
    upper=2.*np.log(max(1.,charge.sum()/minimum))
    output=[]
    for row in records:
        if row['count']!=leader['count']+1:
            output.append(row)
            continue
        score=point(row,choice.event)
        if baseline-score>=upper:
            output.append(row)
            continue
        extra=added_ring(before,row['fractions']['prompt'],charge,modules)
        index=extra['index']
        support=row['neighborhoods'][index]['gate_pmt_support']
        independently_observed = extra['fresh_dominant_pmts'] >= minimum
        if independently_observed and qualified(extra,support,minimum) and finite_core(row,index):
            credit=score_credit(extra,minimum)
            if score+credit>baseline:
                resolved=partition(choice,row)
                if resolved['count']==row['count']:
                    row=dict(resolved,visible_charge_credit=float(credit),visible_charge_evidence=dict(extra,support=support))
        output.append(row)
    return output
