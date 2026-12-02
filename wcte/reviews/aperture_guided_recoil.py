"""Test a distinct short hadron emitted along a measured incoming trajectory."""

import numpy as np

from simultaneous_turns import point


def guides(ranked, particle, start):
    from entrance_track import Aperture
    from linked_pion_tracks import archived_paths
    from wcte.counting import track_counting

    aperture = Aperture()
    distinct = np.cos(track_counting.get().merge_angle_rad)
    seen = []
    for row in ranked:
        paths = archived_paths(row)
        if not paths or paths[0][0] != particle:
            continue
        primary = paths[0][1]
        origin, axis = primary[:3], primary[3:6]
        if (abs(origin[2]-aperture.z) > .008 or np.linalg.norm(origin[:2]) > aperture.radius
                or axis[2] < .92 or start[3:6] @ axis >= distinct):
            continue
        offset = start[:3]-origin
        length = offset @ axis
        if not .04 < length < primary[9] or np.linalg.norm(offset-length*axis) > .19:
            continue
        if any(np.linalg.norm(origin-a) < .033 and axis @ b > .998 for a,b in seen):
            continue
        seen.append((origin,axis))
        yield origin, axis, (max(.015,length-.23), min(primary[9],length+.23))
        if len(seen) >= 2:
            return


def seeds(choice, lead, ranked):
    from beam_window_light import crosses_hardware
    from matched_light_fields import counted
    from physical_pulse import wavefront
    from value_only_receiver import receiver_values
    from visible_charge_comparison import added_ring

    event = choice.event
    model = choice.model
    former = lead['fractions']['prompt']
    modules = event.pmt_ids//100
    cutoff = point(lead,event)-4.*np.log(max(2,len(modules)))
    visited = []
    for row in ranked:
        if point(row,event)<cutoff:
            break
        paths = row.get('_ridge_paths')
        if row['count']!=3 or not paths:
            continue
        extra = added_ring(former,row['fractions']['prompt'],model.q,modules)
        if extra is None or extra['fresh_capped_pe']<choice.minimum or extra['weakest_retention']<.82:
            continue
        for col in counted(row)[extra['index']]:
            ridge = paths.get(col)
            if ridge is None:
                continue
            kind, path, _ = ridge
            if kind not in ('pion','proton') or crosses_hardware(path):
                continue
            if any(kind==k and np.linalg.norm(path[:3]-p[:3])<.08 and path[3:6] @ p[3:6]>.993
                   for k,p in visited):
                continue
            visited.append((kind,path))
            rate = row['_rates'][:, col]
            strength = float(rate.sum())
            flight = wavefront(model.pos, model.normals, path, kind, order=8)[0][0]
            shape = receiver_values(model.pos, model.normals, path, 8, kind)[0]
            template = row['_template']
            delta = template.center[:, col-1]-flight
            order = np.argsort(delta)
            middle = order[np.searchsorted(np.cumsum(rate[order]), .5*strength)]
            clock = row['clocks'][template.time_groups[col-1]] + delta[middle]
            yield kind, path, clock, (0., {}, shape/max(1.e-30,shape.sum()), strength, flight)
            if len(visited) >= 2:
                return


def preserved_light(choice, lead, row):
    from visible_charge_comparison import added_ring
    from wcte.counting import track_counting

    before, after = (record['fractions']['prompt'] for record in (lead, row))
    ring = added_ring(before,after,choice.model.q,choice.event.pmt_ids//100)
    if ring is None:
        return False
    return (ring['weakest_retention'] >= .95 and ring['fresh_share'] >= .75
            and ring['fresh_capped_pe'] >= 1.5*choice.minimum and ring['effective_modules'] >= 4.
            and ring['fresh_dominant_pmts'] >= track_counting.get().min_unique_pmts)


def pair_agrees(choice, lead, candidate, reference):
    from within_module_pattern import measure

    measured = measure(choice,candidate)
    if measured is None or reference is None:
        return False
    charge, joint = np.subtract(measured, reference)
    timing = joint-charge
    combined = 2.*(charge + choice.time_weight*timing)
    if timing.sum() <= 0. or combined.sum()-combined.max(initial=0.) <= np.log(max(2,len(choice.q))):
        return False
    for score, row in ((reference,lead),(measured,candidate)):
        larger = measure(choice,row,32)
        if larger is None or not np.allclose(score,larger,rtol=3.e-7,atol=1.5e-5):
            return False
    return True


def compare(choice, rows, particle):
    from beam_window_light import crosses_hardware
    from finite_daughter import geometry_fit
    from indirect_light import extend
    from receiver_dispersion import rescore
    from residual_charged_track import trial_seed
    from within_module_pattern import measure

    if particle not in ('pion','proton'):
        return []
    event = choice.event
    ranked = sorted((r for r in rows if '_template' in r),key=lambda r:-point(r,event))
    if not ranked:
        return []
    lead = ranked[0]
    if (lead['count'] != 2 or lead.get('visible_charge_credit') or lead.get('resolved_ring_credit')
            or lead.get('electron_turn_posterior') or lead.get('_shared_residual_group')):
        return []
    base_score = point(lead,event)
    candidates = []
    for kind, path, clock, mode in seeds(choice,lead,ranked):
        surveyed = list(guides(ranked,particle,path))
        if not surveyed:
            continue
        seeded = trial_seed(choice,lead,mode,initial_clock=clock)
        if seeded is None:
            continue
        base,col,_ = seeded
        for guide in surveyed:
            fit = geometry_fit(choice,base,col,kind,path,path[10]>=.9999,keep_clocks=True,guide=guide)
            if fit is None or fit['count']!=3 or crosses_hardware(fit['daughter_path']):
                continue
            rivals = [row for row in (fit,extend(choice,fit)) if row is not None and preserved_light(choice,lead,row)]
            for candidate in rescore(choice,rivals):
                charge = (candidate['charge_by_module']-lead['charge_by_module']).sum()
                joint = (candidate['joint_by_module']-lead['joint_by_module']).sum()
                gain = point(candidate,event)-base_score
                if gain > np.log(2.) and charge > 0. and joint > charge:
                    candidates.append((gain,candidate))
    if candidates:
        reference = measure(choice,lead)
        for _, candidate in sorted(candidates,key=lambda item:-item[0]):
            if pair_agrees(choice,lead,candidate,reference):
                return [dict(candidate,label='aperture_guided_recoil_'+candidate['label'])]
    return []
