"""Search the surveyed water volume for a missed, independently timed annulus."""

from functools import lru_cache

import numpy as np
from numba import njit

from simultaneous_turns import point


@njit(cache=True)
def angular_bins(positions, rays, directions):
    out = np.empty((len(positions), len(directions), rays.shape[1]), np.uint8)
    for i in range(len(positions)):
        for j in range(len(directions)):
            axis = directions[j]
            for k in range(rays.shape[1]):
                x, y, z = rays[i,k]
                cosine = x*axis[0] + y*axis[1] + z*axis[2]
                out[i,j,k] = min(120,max(0,int((cosine+1.)*60.+.5)))
    return out


@njit(cache=True)
def best_annulus(bins, exposure, slopes, fisher, shape, shape_square):
    greatest = np.zeros(len(slopes))
    g = np.zeros((len(slopes),121))
    h = np.zeros(121)
    for axis in bins:
        g[:,:] = 0.
        h[:] = 0.
        for j, index in enumerate(axis):
            w = exposure[j]
            h[index] += fisher[j]*w*w
            for t in range(len(slopes)):
                g[t,index] += slopes[t,j]*w
        for profile, square in zip(shape,shape_square):
            denom = h @ square
            if denom > 1.e-12:
                for t in range(len(slopes)):
                    greatest[t] = max(greatest[t], (g[t] @ profile)/np.sqrt(denom))
    return greatest


@lru_cache(maxsize=1)
def geometry():
    from branch_emission import directions
    from timed_charged_light import projected_aperture
    from wctering.likelihood.geometry import BOX,NORMALS,UPPER,active_geometry
    from wctering.seeding.coherent_timing import C,N_GROUP

    ids, pos, normals = active_geometry()
    axes = [np.arange(lo+.09,hi-.055,.34) for lo,hi in BOX]
    coordinates = np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3)
    vertices = coordinates[(UPPER[None]-coordinates@NORMALS.T).min(1)>=.015]
    step = .001*pos[None]-vertices[:,None]
    distance = np.maximum(1.e-5,np.linalg.norm(step,axis=2))
    rays = step/distance[:,:,None]
    cosine = -np.einsum('mij,ij->mi',rays,normals)
    exposure = (projected_aperture(cosine)/(distance**2+.01))
    t = (1000.*N_GROUP/C)*distance
    angle = np.arccos(np.arange(121)/60.-1.)
    kernels = np.exp(-.5*((angle[None]-np.radians([25.,34.,39.,42.])[:,None])/.095)**2)
    return ids,vertices,exposure,t,angular_bins(vertices,rays,directions()[::3]),kernels,kernels*kernels


def sites(choice, base):
    from selected_pulse import resolution
    from terminal_residual import clocks

    ids,vertices,exposure,flight,bins,kernels,squared = geometry()
    model = choice.model
    if not np.array_equal(ids,model.active):
        return []
    total = base['_rates'].sum(1)
    _, gradient = model.obs.score(total,model.ix)
    raw = -gradient
    fisher = (1.-model.obs.r)/(1.+1./model.obs.shape)/np.maximum(total,.045)
    positive = np.maximum(raw[model.ix],0.)
    residual = base['fractions']['prompt'][:,0]
    weight = choice.q*np.maximum(residual,.25*np.minimum(1.,positive))
    time = choice.selection.time
    width = resolution(model.q)
    nominations = []
    for i, vertex in enumerate(vertices):
        corrected = time-flight[i,model.ix]
        phase = np.asarray(clocks(corrected,weight,None)[:2])
        if not len(phase):
            continue
        pulse = np.exp(-.5*((corrected-phase[:,None])/width)**2)
        slopes = np.tile(raw,(len(phase),1))
        slopes[:,model.ix] += positive*(.65*pulse-.4)
        importance = best_annulus(bins[i],exposure[i],slopes,fisher,kernels,squared)
        for value, candidate in zip(importance,phase,strict=True):
            if value>1.2:
                nominations.append((value,vertex,float(candidate)))
    answers = []
    for _, vertex, clock in sorted(nominations,key=lambda row:-row[0]):
        if any(np.linalg.norm(vertex-p)<.22 and abs(clock-t)<1.5 for p,t in answers):
            continue
        answers.append((vertex,clock))
        if len(answers)==10:
            break
    return answers


def fit_candidates(choice, base, *, count=2, particles=('pion','proton'), emission_intervals=False):
    from beam_window_light import crosses_hardware
    from finite_daughter import geometry_fit,seeds
    from indirect_light import extend
    from residual_charged_track import trial_seed
    from terminal_residual import shortlist
    from wide_residual_search import directions

    starts = []
    for mode in shortlist(choice,base,sites(choice,base),directions(),count=12,per_clock=2):
        seeded = trial_seed(choice,base,mode)
        if seeded is None:
            continue
        trial,col,initial = seeded
        for value,kind,track,stop in seeds(choice,trial,col,initial,particles=particles):
            starts.append((value,kind,track,stop,trial,col))
    tried = {}
    for _,kind,track,stop,trial,col in sorted(starts,key=lambda row:-row[0]):
        old = tried.setdefault(kind,[])
        if len(old)>=4 or any(np.linalg.norm(track[:3]-p[:3])<.10 and track[3:6]@p[3:6]>.98 for p in old):
            continue
        old.append(track)
        fit = geometry_fit(choice,trial,col,kind,track,stop,keep_clocks=True)
        if fit is None or fit['count'] != count or crosses_hardware(fit['daughter_path']):
            continue
        wall = extend(choice,fit)
        for row in (fit,wall):
            if row is None:
                continue
            if not emission_intervals:
                yield row
                continue
            from profile_emission_intervals import rebuild

            measured = rebuild(choice,row,direct=fit)
            if measured is not None:
                yield measured


def supported(choice, lead, row):
    from visible_charge_comparison import added_ring

    f,g = (item['fractions']['prompt'] for item in (lead,row))
    support = added_ring(f,g,choice.model.q,choice.event.pmt_ids//100)
    if support is None:
        return False
    minimum = choice.minimum
    return (support['weakest_retention']>=.95 and support['fresh_share']>=.5
            and support['fresh_capped_pe']>=minimum and support['new_capped_pe']>=2.*minimum
            and support['effective_modules']>=3.)


def compare(choice, rows, particle):
    from aperture_guided_recoil import pair_agrees
    from calibrated_receiver_review import interleaving,profile
    from receiver_dispersion import rescore
    from wide_residual_search import references
    from within_module_pattern import measure
    from visible_charge_comparison import added_ring

    if particle not in ('pion','proton'):
        return []
    event = choice.event
    lead = max(rows,key=lambda row:point(row,event))
    if (lead['count']!=1 or lead.get('electron_turn_posterior') or lead.get('resolved_ring_credit')
            or lead.get('visible_charge_credit') or 'replaced_uncounted_prompt_pulse'==lead['label']):
        return []
    residual = lead['fractions']['prompt'][:,0]
    if choice.q @ residual < 3.*choice.minimum:
        return []
    baseline = point(lead,event)
    log_hits = np.log(max(2,len(choice.q)))
    challengers = sorted((row for row in rows if row['count']==2 and point(row,event)>=baseline-2.*log_hits),
                         key=lambda row:-point(row,event))[:3]
    former = lead['fractions']['prompt']
    evidence = [added_ring(former,row['fractions']['prompt'],choice.model.q,event.pmt_ids//100) for row in challengers]
    if not any(s is not None and s['fresh_capped_pe']>=1.5*choice.minimum and s['weakest_retention']>=.90
               for s in evidence):
        return []
    weight = choice.time_weight
    candidates = []
    for base in references(choice,lead):
        for candidate in rescore(choice,list(fit_candidates(choice,base))):
            if not supported(choice,lead,candidate):
                continue
            gain = point(candidate,event)-baseline
            if gain < 2.*log_hits:
                continue
            charge = candidate['charge_by_module']-lead['charge_by_module']
            timing = candidate['joint_by_module']-lead['joint_by_module']-charge
            observed = 2.*(charge+weight*timing)
            if charge.sum()>0. and timing.sum()>0. and gain>observed.max(initial=0.):
                candidates.append((gain,candidate))
    if not candidates:
        return []
    model=choice.model
    layouts=(interleaving(model),(model.active//100+model.active%100)%2)
    fit=profile(choice,lead,layouts)
    reference=measure(choice,lead)
    for gain, candidate in sorted(candidates,key=lambda item:-item[0])[:2]:
        relative = profile(choice,candidate,layouts)-fit+gain
        if min(relative)>log_hits and pair_agrees(choice,lead,candidate,reference):
            return [dict(candidate,label='timed_annulus_'+candidate['label'])]
    return []
