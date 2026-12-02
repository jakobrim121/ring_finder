"""Resolve a terminal pion contour while preserving the measured incoming sections."""

import numpy as np

from charge_probe import charge_state
from charge_starts import allowed_chord, recoil_start
from entrance_track import Aperture
from finite_chains import factory
from linked_pion_tracks import SurveyedInelasticPath, archived_paths
from local_interaction import direction_chart
from material import material
from simultaneous_turns import fit_joint, point
from source import trajectory
from value_only_receiver import kernel
from wcte.counting import track_counting


def prefix(row, incoming):
    from matched_light_fields import counted

    path = archived_paths(row)
    if tuple(particle for particle,_ in path) != (incoming,'pion','pion'):
        return None
    groups = counted(row)
    if not any({1,3}.issubset(g) for g in groups) or not any(5 in g and 1 not in g for g in groups):
        return None
    # Retain the condition in which an independent optical source was fitted
    # but fell below the reporting margin. Compare a charged replacement for
    # that light without sacrificing either measured ring.
    template = row['_template']
    visible = set().union(*map(set,groups))
    if not any(set(g).isdisjoint(visible) for g in template.core_groups):
        return None
    track = np.array([model for _,model in path])
    aperture = Aperture()
    if (abs(track[0,2]-aperture.z)>.012 or track[0,5]<.92
            or np.linalg.norm(track[0,:2])>aperture.radius+.01):
        return None
    return track


def directions(choice, incumbent, rows, endpoint, tangent, score, log_hits):
    from matched_light_fields import counted
    from replace_prompt_pulse import direct_paths
    from visible_charge_comparison import added_ring

    event = choice.event
    modules = event.pmt_ids//100
    previous = incumbent['fractions']['prompt']
    seen = []
    for row in rows:
        if point(row,event) < score-12.*log_hits:
            break
        if row['count'] != 3 or '_template' not in row:
            continue
        light = added_ring(previous,row['fractions']['prompt'],choice.model.q,modules)
        if (light['fresh_capped_pe'] < 2.*choice.minimum or light['weakest_retention'] < .80
                or light['effective_modules'] < 3.):
            continue
        measured = direct_paths(row)
        for column in counted(row)[light['index']]:
            if column not in measured:
                continue
            _, ridge = measured[column]
            axis = ridge[3:6]
            offset = ridge[:3]-endpoint
            if (np.linalg.norm(offset-(offset@axis)*axis) > .20
                    or axis@tangent >= track_counting.get().merge_cosine
                    or any(axis@old>.987 for old in seen)):
                continue
            seen.append(axis)
            yield axis
            if len(seen)==2:
                return


def starts(choice, incumbent, incoming, track, axes):
    """Bracket the measured terminal wavefront and retain distinct charge-fit starts."""
    particles = (incoming,'pion','pion','pion')
    m = choice.model
    solver = factory(choice.event,m.bg,particles,4)
    aperture = Aperture()
    pion = material('pion')
    minimum = float(pion['energy_at'](pion['margin_mm']))
    lg = incumbent.get('_transport')
    response = float(lg[1][-2]) if lg is not None else np.log(m.response)
    diffuse = np.log(max(1.,incumbent['_rates'][:,0].sum()))
    variants = []
    for axis in axes:
        variants.append(axis)
        for basis in direction_chart(axis):
            variants.extend([.9968*axis+.07994*basis,.9968*axis-.07994*basis])

    measured = []
    offsets = aperture.radius*np.array([-.65,0.,.65])
    for dx in offsets:
        for dy in offsets:
            first = track[0,:3]+[dx,dy,0.]
            first[2] = aperture.z
            if np.linalg.norm(first[:2]) >= aperture.radius-.0001:
                continue
            for shift in (-.025,0.,.025):
                main = track.copy()
                main[:,6:9] = 0.
                length = main[-1,9]*main[-1,10]+shift
                if not .015 < length < .95*main[-1,9]:
                    continue
                main[-1,10] = length/main[-1,9]
                energy = float(pion['energy_at'](1000.*(main[-1,9]-length)))
                endpoint = first + ((main[:,9]*main[:,10])[:,None]*main[:,3:6]).sum(0)
                for u in variants:
                    u = u/np.linalg.norm(u)
                    chord = allowed_chord(endpoint,u)
                    if chord is None or chord[0]>.002:
                        continue
                    for fraction in (.62,.75,.88):
                        available = fraction*energy
                        if available < minimum+5.:
                            continue
                        ran = .001*float(pion['range_at'](available))
                        for span in (.07,.115,.17):
                            used = min(span,.96*ran,.98*chord[1])
                            if used < .025:
                                continue
                            option = np.concatenate((first,main[:,3:].ravel(),u,
                                                     [0.,0.,0.,ran,used/ran,track[-1,11],response,diffuse]))
                            charge = charge_state(solver,option,knockon=True,integrate=kernel)[0]
                            measured.append((charge,option))
    prior = []
    for _,initial in sorted(measured,key=lambda r:-r[0]):
        if any(np.linalg.norm(initial[:2]-old[:2])<.028 and initial[30:33]@old[30:33]>.995
               and abs(initial[36]*initial[37]-old[36]*old[37])<.037 for old in prior):
            continue
        checked = recoil_start(solver,initial)
        if checked is None or solver.hardware_margin(checked)<=1.e-6:
            continue
        prior.append(checked)
        yield checked
        if len(prior)==4:
            return


def compare(choice, rows, incoming):
    from aperture_guided_recoil import pair_agrees
    from beam_window_light import crosses_hardware
    from calibrated_receiver_review import interleaving, profile
    from causal_track_geometry import refit
    from chain_sources import paths
    from elastic_terminal_pion import qualifies
    from indirect_light import extend
    from joint_reaction import remainder
    from receiver_dispersion import rescore
    from within_module_pattern import measure

    if incoming not in ('pion','proton'):
        return []
    event = choice.event
    ranked = sorted(rows,key=lambda r:-point(r,event))
    incumbent = ranked[0]
    if (incumbent['count'] != 2 or '_template' not in incumbent or incumbent.get('visible_charge_credit')
            or incumbent.get('resolved_ring_credit') or incumbent.get('electron_turn_posterior')):
        return []
    track = prefix(incumbent,incoming)
    if track is None:
        return []
    score = point(incumbent,event)
    log_hits = np.log(max(2,len(choice.q)))
    position,tangent,_,_ = trajectory(track[-1],np.ones(1))
    axes = list(directions(choice,incumbent,ranked,.001*position[0],tangent[0],score,log_hits))
    if not axes:
        return []

    particles = (incoming,'pion','pion','pion')
    empty = np.empty((len(choice.model.pos),0))
    groups = np.empty(0,dtype=int)
    soft = empty,empty,groups,groups,{},0,(),empty.T
    revisions = []
    for initial in starts(choice,incumbent,incoming,track,axes):
        result = fit_joint(choice,particles,initial,soft,'inelastic',inelastic_chart=SurveyedInelasticPath)
        if result is None:
            continue
        timed = refit(choice,result,'inelastic',emission_times=True,material_chart=SurveyedInelasticPath)
        for candidate in (result,timed):
            if candidate is None or candidate['count']!=3:
                continue
            geom = [p for p,_ in paths(candidate['parameters'][:-2])]
            if any(crosses_hardware(path) for path in geom):
                continue
            if any(remainder(kind,a,[('pion',b)])<-.02 for kind,a,b in zip(particles,geom,geom[1:])):
                continue
            reflected = extend(choice,candidate)
            revisions.extend(r for r in (candidate,reflected) if r is not None and r['count']==3)

    candidates = sorted(rescore(choice,revisions),key=lambda r:-point(r,event))
    candidates = [r for r in candidates if qualifies(choice,incumbent,r,point(r,event)-score,log_hits)]
    if not candidates:
        return []
    active = choice.model.active
    designs = interleaving(choice.model),(active//100+active%100)%2
    base_transfer = profile(choice,incumbent,designs)
    reference = measure(choice,incumbent)
    for result in candidates[:3]:
        gain = point(result,event)-score
        held_out = gain + profile(choice,result,designs)-base_transfer
        if min(held_out)>log_hits and pair_agrees(choice,incumbent,result,reference):
            return [dict(result,label='terminal_after_grouped_track_'+result['label'],
                         terminal_after_grouped_track=dict(gain=float(gain),held_out=held_out.tolist()))]
    return []
