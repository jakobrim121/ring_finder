"""Compare a bright direct recoil with shower light near the beam entrance."""

import numpy as np

from staged_physics.primary import Aperture


def bright_site(choice, incumbent):
    """Find a timed source with substantial charge assigned outside the ring."""
    q = np.minimum(choice.model.q, 2.)
    shares = incumbent['fractions']['prompt']
    rates = incumbent['_rates'][choice.model.ix]
    total = np.maximum(1.e-20,rates.sum(1))
    modules = choice.event.pmt_ids//100
    sites = []
    for columns, _ in incumbent['_shower_sites']:
        if not len(columns):
            continue
        covered = rates[:,columns].sum(1)/total
        unassigned = q*np.minimum(covered,shares[:,0])
        strength = unassigned.sum()
        by_module = np.bincount(modules,weights=unassigned)
        if (strength >= max(2.*choice.minimum, q@shares[:,1])
                and strength**2 >= 3.*(by_module@by_module)):
            sites.append((strength,columns))
    return max(sites,key=lambda value:value[0])[1] if sites else None


def detached_paths(choice, incumbent, site, aperture):
    from finite_daughter import geometry_fit, seeds
    from residual_charged_track import trial_seed
    from ridge_cascade import omit
    from terminal_residual import shortlist
    from wctering.likelihood.geometry import NORMALS, UPPER
    from wide_residual_search import directions

    remainder = omit(incumbent,site,6)
    if remainder['_kept']:
        base = choice.fit(remainder['_template'],iterations=20,initial_clocks=remainder['clocks'])
        if base is None:
            return []
    else:
        base = dict(remainder,fractions={'prompt': np.ones((len(choice.model.q),1))})
    centers = [np.array([0.,0.,aperture.z+depth]) for depth in (.012,.065,.13,.22,.34)]
    lateral = .55*aperture.radius*np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    centers.extend(np.r_[xy,aperture.z+.075] for xy in lateral)
    water = [(origin,None) for origin in centers if np.min(UPPER-NORMALS@origin) > .001]
    paths = []
    for mode in shortlist(choice,base,water,directions(),count=3,per_clock=3):
        provisional = trial_seed(choice,base,mode)
        if provisional is None:
            continue
        fitted,column,geometry = provisional
        for _, daughter, path, stop in seeds(choice,fitted,column,geometry,particles=('pion','proton'))[:2]:
            row = geometry_fit(choice,fitted,column,daughter,path,stop)
            if row is not None and row['count']==1:
                paths.append(row)
    return paths


def entrance_starts(choice, parents, observed, soft, aperture):
    from balanced_search import feasible
    from charge_probe import charge_state
    from charge_starts import allowed_chord, recoil_start
    from finite_chains import factory
    from material import material
    from value_only_receiver import kernel

    model = factory(choice.event,choice.model.bg,parents,3)
    medium = material(parents[0])
    margin = float(medium['energy_at'](medium['margin_mm']))
    energies = np.minimum(medium['energy'][-1]*.96,margin*np.array([1.12,1.45,1.9]))
    ranges = .001*medium['range_at'](energies)
    axis = observed[3:6]
    nuisance = soft[0].sum(1)
    starts = []
    for depth in (.018,.045,.091,.17):
        center = np.array([0.,0.,aperture.z+depth])
        ray = observed[:3] + ((center-observed[:3])@axis)*axis
        radial = np.linalg.norm(ray[:2])
        near = ray[:2]*min(1.,.94*aperture.radius/max(1.e-12,radial))
        for xy in (near,np.zeros(2)):
            entry = np.r_[xy,aperture.z]
            chord = allowed_chord(np.r_[xy,aperture.z+depth],axis)
            if chord is None or chord[0] > .002:
                continue
            length = min(.995*chord[1],observed[9]*observed[10])
            if length < .025:
                continue
            leg = np.r_[axis,np.zeros(3),observed[9],length/observed[9],observed[11]]
            for radius in ranges[ranges>depth]:
                x = np.r_[entry,0.,0.,1.,np.zeros(3),radius,depth/radius,observed[11],leg,
                          np.log(model.response),np.log(max(1.,.12*model.total))]
                x = recoil_start(model,x)
                if x is None or not feasible(model,x) or model.hardware_margin(x) <= 1.e-6:
                    continue
                field = charge_state(model,x,integrate=kernel)[1]
                value = model.obs.score(field+nuisance,model.ix)[0]
                if np.isfinite(value):
                    starts.append((value,depth,x))
    depths = []
    for _, depth, x in sorted(starts,key=lambda row:-row[0]):
        if all(abs(depth-other) > .035 for other in depths):
            yield x
            depths.append(depth)
        if len(depths)==2:
            break


def compare(choice, incumbent, incoming):
    from matched_beam_continuation import matched_scene, preserve
    from simultaneous_turns import fit_joint, point

    if (incoming not in ('pion','proton') or incumbent['count']!=1 or not incumbent.get('_shower_sites')
            or incumbent['neighborhoods'][0]['gate_pmt_support']>=2.*choice.minimum):
        return []
    site = bright_site(choice,incumbent)
    if site is None:
        return []
    aperture = Aperture()
    seeds = sorted(detached_paths(choice,incumbent,site,aperture),key=lambda row:-point(row,choice.event))
    q = np.minimum(choice.model.q,2.)
    background = incumbent['fractions']['prompt'][:,0]
    seen, contenders = [], []
    for seed in seeds:
        path = seed['daughter_path']
        if any(np.linalg.norm(path[:3]-old[:3])<.17 and path[3:6]@old[3:6]>.96 for old in seen):
            continue
        scene = matched_scene(choice,incumbent,seed['fractions']['prompt'][:,1])
        if scene is None:
            continue
        seen.append(path)
        soft, external = scene
        particles = incoming,seed['daughter_particle']
        for x in entrance_starts(choice,particles,path,soft,aperture):
            row = fit_joint(choice,particles,x,soft,'inelastic')
            if row is None or row['count']!=1 or 3 not in row['_kept'][0]:
                continue
            coordinates = row['parameters']
            if coordinates[9]*coordinates[10] > .20 or not preserve(choice,incumbent,row,external):
                continue
            fresh = np.maximum(0.,background-row['fractions']['prompt'][:,0])
            if q@fresh >= 2.*choice.minimum and row['neighborhoods'][0]['gate_pmt_support'] >= 2.*choice.minimum:
                row['label'] = 'short_entrance_recoil'
                contenders.append(row)
        if len(seen)==3:
            break
    return contenders
