"""Test a short deflection followed by a second resolved elastic turn."""

import numpy as np

from elastic_changes import ElasticPath
from local_interaction import direction_chart
from wcte.counting import track_counting


class ResolvedTurns(ElasticPath):
    """Fit the charge inside the two-turn hypothesis instead of letting it merge."""

    def full(self, coordinates):
        physical, jac, margins, derivatives = super().full(coordinates)
        starts = np.array([3, 12, 21])
        axes = np.stack([physical[a:a+3] for a in starts])
        slopes = np.stack([jac[a:a+3] for a in starts])
        cosine = np.einsum('ij,ij->i', axes[:-1], axes[1:])
        d_cosine = (np.einsum('ijk,ij->ik', slopes[:-1], axes[1:])
                    + np.einsum('ijk,ij->ik', slopes[1:], axes[:-1]))
        # A small numerical margin keeps accepted optimizer points strictly
        # on the resolved side of the public angle boundary.
        remaining = track_counting.get().merge_cosine - 1.e-6 - cosine
        return physical, jac, np.r_[margins,remaining], np.vstack([derivatives,-d_cosine])


def short_starts(model, base, minimum_angle):
    from joined_segments import arc
    from value_only_receiver import seed_log_likelihood

    total = base[9]*base[10]
    lengths = (.022, .040, .065)
    phi = 2.*np.pi*np.arange(8)/8.
    offsets = np.column_stack([np.cos(phi), np.sin(phi)])
    records = []
    locations = np.linspace(.2,.78,9)
    for first in locations:
        front = arc(base[:12], 0., first)
        if front is None:
            continue
        for length in lengths:
            cut = first + length / total
            if cut >= .91:
                continue
            middle, last = arc(base[:12],first,cut), arc(base[:12],cut,1.)
            if middle is None or last is None:
                continue
            chart = direction_chart(middle[3:6])
            for turn in (1.50*minimum_angle, 2.35*minimum_angle):
                directions = np.cos(turn)*middle[3:6] + np.sin(turn)*(offsets@chart)
                for axis in directions:
                    center = np.r_[axis, np.zeros(3), middle[9:12]]
                    candidate = np.r_[base[:3], front[3:6], np.zeros(3), front[9:12],
                                      center, last[3:6], np.zeros(3), last[9:12], base[-2:]]
                    records.append((seed_log_likelihood(model,candidate),candidate))
    return sorted(records,key=lambda r:-r[0])


def compare(choice, beam, particle):
    from balanced_search import feasible
    from finite_chains import factory
    from lineage_support import compare as qualified
    from photon_partition import photon_numbers
    from track_coordinates import fit

    if beam[0] is None or beam[3]['count'] != 1:
        return None
    rules = track_counting.get()
    x = np.asarray(beam[1]['parameters'])
    if (not .03 <= rules.merge_angle_rad <= .30 or x[9]*x[10] < .15
            or photon_numbers(choice.model.q).sum() < 3.*choice.minimum):
        return None
    old = beam[3].get('fractions',{}).get('prompt')
    if old is not None and old[:,0].sum() < choice.minimum:
        return None
    parts = (particle,)*3
    probe = factory(choice.event,choice.model.bg,parts,3)
    starts = short_starts(probe,x,rules.merge_angle_rad)
    if not starts:
        return None
    model = factory(choice.event, choice.model.bg, parts, 8)
    best = None
    for _, seed in starts[:3]:
        chart = ResolvedTurns(model,seed)
        start, _, _, _ = chart.full(chart.initial)
        if not feasible(model,start) or model.hardware_margin(start)<=0.:
            continue
        _, final = fit(model,start,32,48,full_likelihood=True,chart=chart,check_initial=True)
        cosines = np.array([final[3:6]@final[12:15],final[12:15]@final[21:24]])
        if np.any(cosines>=rules.merge_cosine) or not feasible(model,final) or model.hardware_margin(final)<=0.:
            continue
        refined = factory(choice.event,choice.model.bg,parts,16)
        state = refined(final,True)
        if abs(state['ll']-model(final,True)['ll'])>.05:
            fine = factory(choice.event,choice.model.bg,parts,32)
            check = fine(final,True)
            if abs(check['ll']-state['ll'])>.05:
                continue
            refined,state = fine,check
        result = qualified(choice,refined,state)
        if result is None or result['count']!=3:
            continue
        from simultaneous_turns import point
        from dataclasses import replace
        dimension=len(chart.initial)-1
        result.update(label='short_elastic_excursion',dimension=dimension,particles=parts,
                      parameters=final,order=refined.order//2,_hard_dimension=dimension,
                      _template=replace(result['_template'],dimensions=dimension))
        if best is None or point(result,choice.event)>point(best,choice.event):
            best=result
    return best
