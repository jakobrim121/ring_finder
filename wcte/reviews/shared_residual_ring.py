"""Keep two optical descriptions together when they illuminate the same cone."""

import numpy as np

from material import material
from module_supported_ring import lower_bound
from prompt_ownership import ownership
from source import trajectory
from visible_charge_comparison import added_ring
from wcte.counting import track_counting


def cone_distance(positions, path, species):
    water = material(species)
    remaining = 1000.*path[9]
    travelled = remaining*path[10]
    visible = np.clip((remaining-water['margin_mm'])/travelled,0.,1.)
    nodes = np.linspace(0.,visible,16)
    center, axis, _, _ = trajectory(path,nodes)
    energy = water['energy_at'](remaining-travelled*nodes)
    speed = np.sqrt(np.maximum(1.e-8,1.-(1.+energy/water['mass'])**-2))
    radius = np.arccos(np.clip(1./(water['index']*speed),0.,1.))
    rays = positions[:,None,:]-center[None]
    rays /= np.maximum(1.e-9,np.linalg.norm(rays,axis=2,keepdims=True))
    angle = np.arccos(np.clip(np.einsum('ijk,jk->ij',rays,axis),-1.,1.))
    return np.abs(angle-radius).min(1)


def group_clocks(trial, groups, receivers):
    template = trial['_template']
    phase = template.center + np.asarray(trial['clocks'])[template.time_groups]
    rate = trial['_rates'][receivers]
    arrival = phase[receivers]
    averages = []
    for group in groups:
        index = np.asarray(group)
        intensity = rate[:,index]
        averages.append((intensity*arrival[:,index-1]).sum(1)/np.maximum(1.e-30,intensity.sum(1)))
    return np.column_stack(averages)


def agreement(choice, ring, path, species, means, light):
    model = choice.model
    window = track_counting.get().merge_angle_rad/np.sqrt(2.)
    inside = cone_distance(model.pos[model.ix],path,species)<=window
    same_pulse = np.abs(means-means[:,ring,None])<=2.*choice.selection.width[model.ix,None]
    return ((inside[:,None]&same_pulse)*light).sum(0)/np.maximum(1.e-30,light.sum(0))


def merge(choice, leader, trial):
    if trial['count'] != leader['count'] + 1:
        return trial
    before = leader['fractions']['prompt']
    current = trial['fractions']['prompt']
    model = choice.model
    ids = choice.event.pmt_ids
    evidence = added_ring(before,current,model.q,ids//100)
    new = evidence['index']
    path = trial['daughter_path']
    t = trial['_template']
    groups = list(trial.get('_kept',t.core_groups))
    if not any(np.array_equal(path,trial['_ridge_paths'][c][1]) for c in groups[new] if c in trial['_ridge_paths']):
        return trial
    light = np.minimum(model.q,2.)[:,None]*current[:,1:]
    means = group_clocks(trial,groups,model.ix)
    coverage = agreement(choice,new,path,trial['daughter_particle'],means,light)
    coverage[new] = 0.
    same = int(np.argmax(coverage))
    if coverage[same]<.75:
        return trial
    return combine(choice,trial,groups,same,new,'shared_residual_cone_')


def combine(choice, trial, groups, same, new, label):
    model,selection = choice.model,choice.selection
    ids = choice.event.pmt_ids
    t = trial['_template']
    phase = t.center+np.asarray(trial['clocks'])[t.time_groups]

    columns = tuple(sorted(set(groups[same])|set(groups[new])))
    groups[same] = columns
    del groups[new]
    mask = np.array([sum(1<<i for i in columns)],np.int64)
    _, presence = ownership(selection.time,selection.gate,trial['_rates'][model.ix],phase[model.ix],
                              selection.width[model.ix],model.obs.offsets,model.obs.coefficients,mask)
    measured = lower_bound(ids,presence[:,0])
    region = dict(trial['neighborhoods'][same],**{'gate_'+k:v for k,v in measured.items()})
    neighborhoods = trial['neighborhoods'].copy()
    neighborhoods[same] = region
    del neighborhoods[new]
    split = {}
    for name, old in trial['fractions'].items():
        shares = old.copy()
        shares[:,same+1] += shares[:,new+1]
        split[name] = np.delete(shares,new+1,axis=1)
    return dict(trial,label=label+trial['label'],count=trial['count']-1,
                fractions=split,neighborhoods=neighborhoods,_kept=tuple(groups),_shared_residual_group=columns)


def direct_geometry(trial, groups):
    from chain_sources import paths

    geometry = {c:(species,np.asarray(path)) for c,(species,path,_) in trial.get('_ridge_paths',{}).items()}
    chain = {}
    if '_transport' in trial:
        species, state = trial['_transport']
        for i,((path,_),kind) in enumerate(zip(paths(np.asarray(state)[:-2]),species,strict=True)):
            column = 1+2*i
            chain[column] = i
            geometry.setdefault(column,(kind,path))
    if 'branch_path' in trial:
        geometry.setdefault(trial['_rates'].shape[1]-2,(trial['branch_particle'],np.asarray(trial['branch_path'])))
    for cols,path in trial.get('_electron_paths',()):
        if len(cols)==1:
            geometry.setdefault(cols[0],('electron',np.asarray(path)))
    anchors, sections = {}, {}
    for i,group in enumerate(groups):
        found = [c for c in group if c in geometry]
        if len(found)==1:
            column, = found
            anchors[i] = geometry[column]
            if column in chain:
                sections[i] = chain[column]
    return anchors,sections


def reconcile(choice, trial):
    """Group nearly coincident light while preserving resolved transport turns."""
    t = trial.get('_template')
    if t is None or trial['count']<2 or '_shared_residual_group' in trial:
        return trial
    groups = list(trial.get('_kept',t.core_groups))
    if len(groups)!=trial['count'] or len(t.amplitudes)>=63:
        return trial
    anchors,sections = direct_geometry(trial,groups)
    if not anchors:
        return trial
    means = group_clocks(trial,groups,choice.model.ix)
    light = choice.q[:,None]*trial['fractions']['prompt'][:,1:]
    matches = {i:agreement(choice,i,p,kind,means,light) for i,(kind,p) in anchors.items()}
    proposals = []
    for i,score in matches.items():
        for other in np.flatnonzero(score>=.95):
            if other==i:
                continue
            if (trial['count'] >= 4 and other not in anchors
                    and trial['neighborhoods'][other]['gate_pmt_support'] >= 4.*choice.minimum):
                # Crowded events can contain bright, independently observed
                # components that lie on another path's projected contour.
                # Require geometry and timing evidence in both directions.
                continue
            if other in anchors:
                if matches[other][i]<.95 or anchors[i][1][3:6]@anchors[other][1][3:6]<track_counting.get().merge_cosine:
                    continue
            if i in sections and other in sections:
                left,right = sorted((sections[i],sections[other]))
                if any(left<k<right for k in sections.values()):
                    continue
            proposals.append((min(score[other],matches[other][i]) if other in matches else score[other],i,int(other)))
    if not proposals:
        return trial
    _,first,second = max(proposals)
    return combine(choice,trial,groups,first,second,'common_cone_')
