"""Profile a separately measured section with the other fitted ring light retained."""

import numpy as np

from chain_sources import paths
from charge_starts import weighted_quantile
from finite_daughter import geometry_fit, seeds
from material import material
from physical_pulse import wavefront
from residual_charged_track import trial_seed
from retained_section_lepton import below_is_preferred, compare as short_lepton
from shower_recoil import collapse
from visible_charge_comparison import added_ring, qualified


def nominate(choice, leader, records):
    cap = np.minimum(choice.model.q, 2.)
    before = leader['fractions']['prompt'][:,0]
    modules = choice.event.pmt_ids//100
    for row in records:
        if '_transport' not in row or row is leader or row['count']<leader['count']:
            continue
        particles, coordinates = row['_transport']
        if len(particles)<2:
            continue
        t = row['_template']
        groups = row.get('_kept',t.core_groups)
        if len(groups)!=row['count']:
            continue
        for i, group in enumerate(groups):
            if len(group)!=1:
                continue
            column, = group
            # Each transported section has direct and below-margin columns.
            if not 3 <= column < 2*len(particles) or column%2 != 1:
                continue
            fraction = row['fractions']['prompt'][:,i+1]
            fresh = cap*np.minimum(fraction,before)
            pe = fresh.sum()
            if pe < max(2.*choice.minimum,.70*(cap@fraction)) or np.count_nonzero(fresh>.45) < choice.minimum:
                continue
            spread = np.bincount(modules,weights=fresh)
            if pe**2 < 4.*(spread@spread):
                continue
            j = (column-1)//2
            path = paths(np.asarray(coordinates)[:-2])[j][0]
            field = row['_rates'][:,column]
            if field.sum()>1.:
                yield pe, row, column, particles[j], path, field/field.sum(), fresh


def prepare(choice, leader, row, column, species, path, shape, fresh):
    model = choice.model
    t = row['_template']
    old_clock = row['clocks'][t.time_groups[column-1]]
    motion = wavefront(model.pos,model.normals,path,species,order=4)[0][0]
    phase = t.center[:,column-1]+old_clock-motion
    clock = weighted_quantile(phase[model.ix],fresh,[.50])[0]
    active = leader['_rates'][model.ix]
    total = np.maximum(1.e-20,active.sum(1))
    occupied = {c for group in leader.get('_kept',leader['_template'].core_groups) for c in group}
    possibilities = []
    for slots, site in leader.get('_shower_sites',()):
        if not occupied.isdisjoint(slots):
            continue
        light = np.minimum(model.q,2.)*active[:,slots].sum(1)/total
        agreement = np.minimum(fresh,light).sum()/fresh.sum()
        if agreement >= .35:
            possibilities.append((agreement,slots,site))
    replaced = None
    retain_shower = False
    if possibilities:
        _, slots, site = max(possibilities,key=lambda r:r[0])
        rival = collapse(choice,leader,slots,site)
        if rival is not None:
            base, c, geometries, _ = rival
            base['clocks'][-1] = clock
            replaced = base,c,(geometries[0],0)
            shower = np.minimum(model.q,2.)*active[:,slots].sum(1)/total
            outside = shower[fresh < .05].sum()
            retain_shower = outside >= choice.minimum and fresh.sum() >= 3.*choice.minimum
    water = material(species)
    energy = float(water['energy_at'](1000.*path[9]*(1.-.5*path[10])))
    beta = np.sqrt(max(1.e-12,1.-(1.+energy/water['mass'])**-2))
    angle = np.degrees(np.arccos(np.clip(1./(water['index']*beta),0.,1.)))
    geometry = dict(vertices=[1000.*(path[:3]+.5*path[9]*path[10]*path[3:6])],axes=[path[3:6]],
                    lengths_mm=[0.],openings_deg=[angle],widths_deg=[np.degrees(np.exp(path[11]))])
    seed = (0.,geometry,shape,row['_rates'][:,column].sum(),motion)
    if replaced is None:
        return trial_seed(choice,leader,seed,initial_clock=clock), None
    return replaced, (seed,clock) if retain_shower else None


def supported(choice, before, trial, expected_count, modules):
    if trial is None or trial['count']!=expected_count:
        return False
    added = added_ring(before,trial['fractions']['prompt'],choice.model.q,modules)
    support = trial['neighborhoods'][added['index']]['gate_pmt_support']
    return qualified(added,support,choice.minimum) and added['weakest_retention']>=.88


def with_shower(choice, leader, seed, clock, species, path):
    """Keep timed shower emission that lies outside the proposed direct cone."""
    base = trial_seed(choice,leader,seed,initial_clock=clock)
    if base is None:
        return None
    ready,column,_ = base
    for name in ('_electron_paths','_ridge_paths'):
        if name in leader:
            ready[name] = leader[name]
    row = geometry_fit(choice,ready,column,species,path,path[10]>=.9999,keep_clocks=True)
    if row is not None:
        row['_shower_sites'] = leader['_shower_sites']
        row['label'] = 'track_with_retained_shower_' + row['label']
    return row,ready,column


def compare_contour(choice, leader, ready, column, trial, geometry, top):
    """Compare a recovered track with a stopped lepton on the same detector light."""
    from simultaneous_turns import point

    trial['_recovered_section_column'] = column
    if point(trial,choice.event) < top-2.*np.log(len(choice.model.q)):
        return [trial]
    control = None
    if geometry is not None:
        soft = seeds(choice,ready,column,geometry,particles=('electron',))
        if soft:
            groups = tuple(g for g in ready.get('_kept',ready['_template'].core_groups) if column not in g)
            control = geometry_fit(choice,dict(ready,_kept=groups),column,'electron',
                                   soft[0][2],True,below_margin=True)
            if control is not None and control['count'] != leader['count']:
                control = None
    added = added_ring(leader['fractions']['prompt'],trial['fractions']['prompt'],
                       choice.model.q,choice.event.pmt_ids//100)
    lepton = short_lepton(choice,leader,ready,column,trial,added)
    alternatives = [] if below_is_preferred(choice,trial,lepton,added['index']) else [trial]
    if control is not None:
        alternatives.append(control)
    return alternatives


def compare(choice, leader, records):
    from simultaneous_turns import point

    if not 1 <= leader['count'] <= 3 or '_template' not in leader or len(leader['_template'].amplitudes)>=60:
        return []
    before = leader['fractions']['prompt']
    q = choice.model.q
    if np.minimum(q,2.)@before[:,0] < 3.*choice.minimum:
        return []
    out, used = [], []
    modules = choice.event.pmt_ids//100
    top = point(leader,choice.event)
    for _, row, column, species, path, shape, fresh in sorted(nominate(choice,leader,records),key=lambda r:-r[0]):
        if any(np.minimum(shape,old).sum() >= .84 for old in used):
            continue
        used.append(shape)
        base, independent = prepare(choice,leader,row,column,species,path,shape,fresh)
        trial = None
        if base is not None:
            ready,c,geometry = base
            trial = geometry_fit(choice,ready,c,species,path,path[10]>=.9999,keep_clocks=True)
            if supported(choice,before,trial,leader['count']+1,modules):
                trial['label'] = 'retained_track_section_' + trial['label']
                out.extend(compare_contour(choice,leader,ready,c,trial,geometry,top))
        if independent is not None and (trial is None or point(trial,choice.event)<top):
            seed,clock = independent
            branch = with_shower(choice,leader,seed,clock,species,path)
            if branch is not None:
                shared,ready,column = branch
                if supported(choice,before,shared,leader['count']+1,modules):
                    out.extend(compare_contour(choice,leader,ready,column,shared,None,top))
        if len(used)>=2:
            break
    return out
