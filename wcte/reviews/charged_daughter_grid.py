"""Nominate a light hadron at several positions along a measured incoming track."""

import numpy as np

from local_interaction import direction_chart
from material import material
from simultaneous_turns import fit_joint, nuisance, point
from value_only_receiver import receiver_values
from wcte.counting import track_counting


def returned_beam(row, particle):
    if row['count'] != 3 or '_transport' not in row:
        return None
    particles, params = row['_transport']
    if tuple(particles) != (particle,) * 3:
        return None
    sections = np.asarray(params[3:-2]).reshape(3,9)
    axis = sections[:,:3]
    length = sections[:,6] * sections[:,7]
    cosine = track_counting.get().merge_cosine
    if (axis[0] @ axis[2] < cosine or np.any(np.einsum('ij,ij->i', axis[:-1], axis[1:]) >= cosine)
            or length[1] > .35*min(length[0],length[2])):
        return None
    outer = length[[0,2]] @ axis[[0,2]]
    return np.asarray(params), outer/np.linalg.norm(outer), length.sum()


def measured_light(choice, row, params):
    light = nuisance(row)
    if light is None or light[6]:
        return None
    template = row['_template']
    phase = template.center[:,6:] + np.asarray(row['clocks'])[template.time_groups[6:]]
    fixed = row['_rates'][:,0] + light[0].sum(1)
    return (*light[:1], phase, *light[2:]), fixed, np.exp(params[-2])


def seeds(choice, state, fixed, gain, parent, daughter):
    from charge_starts import allowed_chord

    params, axis, total = state
    model = choice.model
    table = material(daughter)
    frame = direction_chart(axis)
    azimuth = (np.arange(12)+.5)*2.*np.pi/12.
    delta = np.column_stack([np.cos(azimuth),np.sin(azimuth)]) @ frame
    cut = track_counting.get().merge_angle_rad
    directions = np.vstack([np.cos(tilt)*axis + np.sin(tilt)*delta for tilt in (cut,1.7*cut,2.7*cut)])
    opening = np.array([.48,.58,.65,.69])
    speed = np.minimum(.994,1./(table['index']*np.cos(opening)))
    ranges = .001*table['range_at'](table['mass']*(1./np.sqrt(1.-speed**2)-1.))
    width = params[11]
    at = []
    for fraction in (.38,.55,.70,.80,.90):
        length = fraction*total
        first = np.r_[params[:3], axis, np.zeros(3), params[9], length/params[9], width]
        if first[10] >= 1.:
            continue
        vertex = params[:3] + axis*length
        incoming = receiver_values(model.pos, model.normals, first, 4, parent).sum(0) * (1000.*length*gain)
        base = fixed + incoming
        ranked = []
        for a in directions:
            chord = allowed_chord(vertex, a)
            if chord is None or chord[0] > .002:
                continue
            for ran in ranges:
                distance = min(ran, chord[1], max(.075,total-length))
                if distance <= .025:
                    continue
                fit = np.r_[vertex, a, np.zeros(3), ran, distance/ran, width]
                light = receiver_values(model.pos,model.normals,fit,4,daughter).sum(0) * (1000.*distance*gain)
                likelihood = model.obs.score(base+light,model.ix)[0]
                ranked.append((likelihood,np.r_[first,fit[3:],params[-2:]]))
        if ranked:
            at.append(max(ranked,key=lambda r:r[0]))
    return sorted(at,key=lambda r:-r[0])


def independently_illuminated(choice, original, fitted):
    cap = np.minimum(choice.model.q, 2.)
    old = original['fractions']['prompt'][:,1:].sum(1)
    rings = fitted['fractions']['prompt'][:,1:]
    if cap @ np.minimum(old, rings.sum(1)) < .90*(cap @ old):
        return False
    exclusive = cap[:,None] * np.maximum(0., rings - rings[:,::-1])
    for light in exclusive.T:
        by_module = np.bincount(choice.event.pmt_ids//100, weights=light)
        total = light.sum()
        if total < 2.*choice.minimum or total**2 < 3.*(by_module @ by_module):
            return False
    return True


def compare(choice, row, particle):
    if particle != 'proton':
        return []
    state = returned_beam(row, particle)
    if state is None:
        return []
    retained = measured_light(choice, row, state[0])
    if retained is None:
        return []
    light, fixed, gain = retained
    best = point(row, choice.event)
    selected = None
    for _, x in seeds(choice,state,fixed,gain,particle,'pion')[:4]:
        try:
            fit = fit_joint(choice,(particle,'pion'),x,light,'inelastic')
        except ValueError as exc:
            if str(exc) != 'Unphysical range':
                raise
            continue
        if fit is None or fit['count'] != 2 or not independently_illuminated(choice, row, fit):
            continue
        score = point(fit, choice.event)
        if score > best:
            selected, best = fit, score
    if selected is None:
        return []
    selected['label'] = 'proton_to_pion_with_retained_light'
    return [selected]
