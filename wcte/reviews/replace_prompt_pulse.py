"""Compare a measured outgoing track with a competing uncounted pulse."""

import numpy as np

from chain_sources import paths
from matched_light_fields import background_blocks
from visible_charge_comparison import added_ring


def direct_paths(row):
    result = {int(column):(kind,np.asarray(path)) for column,(kind,path,_) in row.get('_ridge_paths',{}).items()}
    if '_transport' in row:
        kinds,coordinates = row['_transport']
        for j,((path,_),kind) in enumerate(zip(paths(np.asarray(coordinates)[:-2]),kinds,strict=True)):
            result.setdefault(1+2*j,(kind,path))
    if 'branch_path' in row:
        end = row.get('_wall_return_start',row['_rates'].shape[1])
        result.setdefault(end-2,(row['branch_particle'],np.asarray(row['branch_path'])))
    return result


def nominate(choice, incumbent, records):
    model = choice.model
    q = np.minimum(model.q,2.)
    background = q*incumbent['fractions']['prompt'][:,0]
    modules = choice.event.pmt_ids//100
    for row in records:
        if row is incumbent or row['count'] < incumbent['count'] or '_template' not in row:
            continue
        tracks = direct_paths(row)
        if not tracks:
            continue
        rates = row['_rates'][model.ix]
        total = np.maximum(1.e-20,rates.sum(1))
        template = row['_template']
        for column,(kind,path) in tracks.items():
            if kind not in ('pion','proton') or not 0 < column < rates.shape[1]:
                continue
            assigned = rates[:,column]/total
            candidate = np.minimum(q*assigned,background)
            mass = candidate.sum()
            by_module = np.bincount(modules,weights=candidate)
            if mass < 1.25*choice.minimum or mass**2 < 3.*(by_module@by_module):
                continue
            clock = row['clocks'][template.time_groups[column-1]]
            arrival = template.center[:,column-1]+clock
            field = row['_rates'][:,column]
            yield mass,kind,path,field,arrival,candidate


def without_pulse(choice, incumbent, block):
    from ridge_cascade import omit

    variant = omit(incumbent,block.columns,block.dimensions)
    row = choice.fit(variant['_template'],iterations=20,initial_clocks=variant['clocks'])
    if row is None or row['count']!=incumbent['count']:
        return None
    for name in ('_transport','_kept','_hard_dimension','_electron_paths','scattering_cost'):
        if name in variant:
            row[name] = variant[name]
    return row


def incompatible_with_entry(choice, incumbent, candidate, column, new_ring):
    """Check the earliest possible birth against a resolved beam entrance."""
    from matched_light_fields import counted
    from staged_physics.primary import Aperture
    from wctering.seeding.coherent_timing import C

    transport = incumbent.get('_transport')
    if incumbent['count'] != 1 or transport is None:
        return False
    particles, parameters = transport
    sections = set(range(1, 2*len(particles), 2))
    groups = counted(incumbent)
    if len(sections) < 2 or len(groups) != 1 or not sections.issubset(groups[0]):
        # A single visible, connected path anchors the beam clock only
        # when its charged sections establish that common wavefront.
        return False
    aperture = Aperture()
    origin = parameters[:3]
    if (abs(origin[2] - aperture.z) > 1.e-6 or np.linalg.norm(origin[:2]) > aperture.radius
            or parameters[5] <= 0.):
        return False
    clocks = incumbent['_template'].time_groups
    entrance_group = clocks[0]
    if any(clocks[section-1] != entrance_group for section in sections):
        return False
    outgoing_group = candidate['_template'].time_groups[column-1]
    elapsed = candidate['clocks'][outgoing_group] - incumbent['clocks'][entrance_group]
    flight = 1000. * np.linalg.norm(candidate['daughter_path'][:3] - origin) / C
    width = choice.selection.width[choice.model.ix]
    primary = incumbent['fractions']['prompt'][:,1]
    outgoing = candidate['fractions']['prompt'][:,new_ring+1]
    uncertainty = np.hypot(np.average(width,weights=choice.q*primary),
                           np.average(width,weights=choice.q*outgoing))
    return elapsed + 2.*uncertainty < flight


def track_endings(choice, starting, column, kind, path):
    from finite_daughter import geometry_fit
    from material import material

    stopped = path[10] >= .9999
    fit = geometry_fit(choice,starting,column,kind,path,stopped,keep_clocks=True)
    if fit is not None:
        yield fit, False
    if stopped:
        return
    ending = fit['daughter_path'] if fit is not None else path
    unseen = 1000.*ending[9]*(1.-ending[10])
    if unseen <= min(10.,material(kind)['margin_mm']):
        # A short final portion below the counting margin may leave no
        # visible termination. Test stopping with one fewer parameter.
        nested = geometry_fit(choice,starting,column,kind,ending,True,keep_clocks=True)
        if nested is not None:
            yield nested, True


def retains_short_lepton(choice, incumbent, observed, new_ring):
    """Protect a fitted low-energy source that already explains most of the new light."""
    from matched_light_fields import counted
    from material import material
    from retained_section_lepton import pulse_share
    from simultaneous_turns import point

    if not incumbent.get('_ridge_paths'):
        return False
    dq = observed['charge_by_module'] - incumbent['charge_by_module']
    dj = observed['joint_by_module'] - incumbent['joint_by_module']
    strongest = float(np.max(2.*(.65*dq + .35*dj)))
    gain = point(observed, choice.event) - point(incumbent, choice.event)
    if dj.sum() > 0. and gain > strongest:
        return False
    occupied = {column for group in counted(incumbent) for column in group}
    ring = observed['fractions']['prompt'][:, new_ring+1]
    cap = np.minimum(choice.model.q, 2.)
    control = np.zeros_like(ring)
    for column, (kind, path, _) in incumbent['_ridge_paths'].items():
        if column in occupied or kind != 'electron' or 1000.*path[9] >= material(kind)['margin_mm']:
            continue
        control += pulse_share(choice,incumbent,column)
    shared = cap @ np.minimum(ring,control)
    return bool(shared >= max(choice.minimum, .5*(cap @ ring)))


def compare(choice, incumbent, records):
    from beam_window_light import crosses_hardware
    from charge_starts import weighted_quantile
    from physical_pulse import wavefront
    from receiver_dispersion import rescore
    from residual_charged_track import trial_seed
    from retained_section_lepton import below_is_preferred, compare as short_lepton
    from shared_residual_ring import reconcile
    from simultaneous_turns import point
    from value_only_receiver import receiver_values

    if incumbent['count'] not in (1,2) or '_template' not in incumbent:
        return []
    before = incumbent['fractions']['prompt']
    model = choice.model
    charge = model.q
    if np.minimum(charge,2.)@before[:,0] < 3.*choice.minimum:
        return []
    blocks = list(background_blocks(incumbent))
    if not blocks:
        return []
    ranked = sorted(nominate(choice,incumbent,records),key=lambda row:-row[0])
    groups = incumbent['_rates'][model.ix]
    denominator = np.maximum(1.e-20,groups.sum(1))
    known = [(block,groups[:,block.columns].sum(1)/denominator) for block in blocks]
    backgrounds = {}
    tried, candidates = [], []
    modules = choice.event.pmt_ids//100
    baseline = point(incumbent,choice.event)
    for _,kind,path,field,arrival,residual in ranked:
        if any(other==kind and np.linalg.norm(path[:3]-x[:3])<.07 and path[3:6]@x[3:6]>.986
               for other,x in tried):
            continue
        possible = sorted(((float(residual@share),block) for block,share in known),key=lambda pair:-pair[0])
        if not possible or possible[0][0]<1.:
            continue
        tried.append((kind,path))
        radiation = receiver_values(model.pos,model.normals,path,8,kind)[0]
        if radiation.sum()<=1.e-15:
            continue
        shape = radiation/radiation.sum()
        phase = wavefront(model.pos,model.normals,path,kind,order=8)[0][0]
        clock = weighted_quantile(arrival[model.ix]-phase[model.ix],residual,[.50])[0]
        for strength,block in possible[:2]:
            if strength<1.:
                break
            key = tuple(block.columns)
            if key not in backgrounds:
                backgrounds[key] = without_pulse(choice,incumbent,block)
            scene = backgrounds[key]
            if scene is None:
                continue
            seeded = trial_seed(choice,scene,(0.,{},shape,field.sum(),phase),initial_clock=clock)
            if seeded is None:
                continue
            starting, column, _ = seeded
            for row, nested_stop in track_endings(choice,starting,column,kind,path):
                if row['count']!=incumbent['count']+1 or crosses_hardware(row['daughter_path']):
                    continue
                row = reconcile(choice,row)
                if row['count']!=incumbent['count']+1:
                    continue
                evidence = added_ring(before,row['fractions']['prompt'],charge,modules)
                support = row['neighborhoods'][evidence['index']]['gate_pmt_support']
                if (evidence['weakest_retention']>=.90 and evidence['fresh_share']>=.70
                        and evidence['fresh_capped_pe']>=2.*choice.minimum and evidence['effective_modules']>=4.
                        and evidence['fresh_dominant_pmts']>=choice.minimum and support>=2.*choice.minimum):
                    if incompatible_with_entry(choice,incumbent,row,column,evidence['index']):
                        continue
                    scored, = rescore(choice,[row])
                    if point(scored,choice.event) <= baseline+1.e-9:
                        continue
                    if nested_stop and retains_short_lepton(choice,incumbent,scored,evidence['index']):
                        continue
                    soft = short_lepton(choice,incumbent,starting,column,row,evidence)
                    if below_is_preferred(choice,row,soft,evidence['index']):
                        continue
                    scored['label'] = 'replaced_uncounted_prompt_pulse'
                    candidates.append(scored)
        if len(tried)>=3:
            break
    return candidates
