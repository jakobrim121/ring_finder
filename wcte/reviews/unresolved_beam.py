"""Fit several measured, unresolved deflections as one incoming charged ring."""

import numpy as np

from elastic_changes import ElasticPath
from indirect_light import extend as wall_return
from joined_segments import arc
from matched_elastic_light import matched_light
from overlapping_beam_light import shares_beam_light
from simultaneous_turns import fit_joint, point
from source import trajectory
from wcte.counting import track_counting


class OneRing(ElasticPath):
    def full(self, coordinates):
        x, j, margin, derivative = super().full(coordinates)
        u = x[3:-2].reshape(3, 9)[:, :3]
        du = j[3:-2].reshape(3, 9, j.shape[1])[:, :3]
        angle = np.einsum('ij,ij->i', u[:-1], u[1:]) - track_counting.get().merge_cosine
        d_angle = np.einsum('ijk,ij->ik', du[:-1], u[1:]) + np.einsum('ijk,ij->ik', du[1:], u[:-1])
        # The middle interval separates the two unresolved changes, so no
        # preceding one-centimetre window can contain both junctions.
        length = x[18] * x[19] - .010001
        d_length = j[18] * x[19] + j[19] * x[18]
        return x, j, np.r_[margin, angle, length], np.vstack([derivative, d_angle, d_length])


def compare(choice, records, beam, particle):
    lead = max(records, key=lambda r: point(r, choice.event))
    if beam[0] is None or beam[3]['count'] != 1 or not shares_beam_light(choice, lead):
        return []
    anchor = np.asarray(beam[1]['parameters'])
    if anchor[9] * anchor[10] < .10:
        return []
    soft = matched_light(lead, replace_all=True)
    fits = segments(choice, anchor, particle, soft, 1, 'unresolved_beam_turns')
    if '_wall_return_start' not in lead or max([lead, *fits], key=lambda row: point(row, choice.event))['count'] == 1:
        return fits
    # The shared wall-return yield connects otherwise independent emitters.
    # Preserve their direct light and regenerate the common reflected field
    # after fitting the continuous path and its retained nuisance sources.
    direct = matched_light(lead, replace_all=True, regenerate_wall=True)
    if direct[0].shape[1] > soft[0].shape[1]:
        fits.extend(segments(choice, anchor, particle, direct, 1, 'unresolved_beam_with_independent_light'))
    return fits


def segments(choice, anchor, particle, soft, count, label):
    best = None
    for breaks in ((0., .16, .52, 1.), (0., .34, .67, 1.), (0., .23, .74, 1.), (0., .13, .57, 1.)):
        legs = [arc(anchor[:12], left, right) for left, right in zip(breaks[:-1], breaks[1:])]
        if any(p is None for p in legs):
            continue
        # Midpoints of an incoming smooth fit describe the seed chords.
        directions = trajectory(anchor[:12], .5 * (np.asarray(breaks[:-1]) + breaks[1:]))[1]
        for leg, direction in zip(legs, directions):
            leg[3:6], leg[6:9] = direction, 0.
            leg[11] = np.clip(leg[11], np.log(.020), np.log(.050))
        start = np.r_[anchor[:3], *[leg[3:] for leg in legs], anchor[-2:]]
        trial = fit_joint(choice, (particle,) * 3, start, soft, True, elastic_chart=OneRing)
        if trial is not None and trial['count'] == count and (best is None or point(trial, choice.event) > point(best, choice.event)):
            best = trial
    if best is None:
        return []
    best['label'] = label
    reflected = wall_return(choice, best)
    return [best, reflected] if reflected is not None and reflected['count'] == count else [best]
