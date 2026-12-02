"""Resolve a bright oblique daughter when the short entering hadron is below ring visibility."""

from dataclasses import replace

import numpy as np

from entrance_track import Aperture
from intervening_hadron_tracks import AperturePath
from simultaneous_turns import point


def nominate(choice):
    from branch_emission import directions
    from entrance_track import Aperture
    from terminal_residual import shortlist
    from wcte.fast_track_search import diffuse

    port = Aperture()
    reference = diffuse(choice)
    azimuth = np.arange(6) * np.pi / 3.
    face = np.vstack([np.zeros(2), .57 * port.radius *
                      np.column_stack([np.cos(azimuth), np.sin(azimuth)])])
    axes = directions()
    axes = axes[axes[:, 2] < np.cos(np.radians(11.))]
    options = []
    for depth in (.014, .045, .092, .148):
        nodes = [(np.r_[xy, port.z + depth], None) for xy in face]
        options.extend(shortlist(choice, reference, nodes, axes, count=5, per_clock=2))
    retained = []
    for _, g, _, yield_, _ in sorted(options, key=lambda p:-p[0]):
        point = np.asarray(g["vertices"][0]) * .001
        axis = np.asarray(g["axes"][0])
        opening = np.radians(g["openings_deg"][0])
        if any(np.linalg.norm(point - old) < .039 and axis @ a > .995
               and abs(opening - theta) < .045 for old,a,theta,_ in retained):
            continue
        retained.append((point, axis, opening, yield_))
        if len(retained) == 12:
            break
    return retained


def starts(choice, incoming, modes):
    from beam_window_light import crosses_hardware
    from charge_probe import charge_state
    from charge_starts import allowed_chord, recoil_start
    from entrance_track import Aperture
    from finite_chains import factory
    from joint_reaction import remainder
    from material import material
    from value_only_receiver import kernel, receiver_values

    port = Aperture()
    model = choice.model
    parent = material(incoming)
    axial = np.array([0., 0., 1.])
    floor = float(parent["energy_at"](parent["margin_mm"]))
    best = []
    for daughter in ("pion", "proton"):
        water = material(daughter)
        masses = (incoming, daughter)
        transport = factory(choice.event, model.bg, masses, 3)
        min_kinetic = float(water["energy_at"](water["margin_mm"]))
        for birth,axis,opening,amplitude in modes:
            chord = allowed_chord(birth,axis)
            if chord is None or chord[1] < .024 or chord[0] > .001:
                continue
            beta = 1. / (water["index"] * np.cos(opening))
            energy = water["mass"] * (1. / np.sqrt(max(1.e-4, 1. - beta**2)) - 1.)
            energies = np.unique(np.clip(energy * np.asarray([.91, 1.10, 1.35, 1.72]),
                                         min_kinetic + 4., .992 * water["energy"][-1]))
            entrance = np.r_[birth[:2], port.z]
            depth = birth[2] - port.z
            for kinetic in energies:
                r = .001 * float(water["range_at"](kinetic))
                extent = min(.990 * r, .990 * chord[1])
                if extent < .024:
                    continue
                seed = np.r_[birth,axis,np.zeros(3),r,.5*extent/r,np.log(.065)]
                accept = receiver_values(model.pos,model.normals,seed,3,daughter).sum()
                infer = amplitude / max(1.e-20,model.response*1000.*accept)
                lengths = np.unique(np.clip(np.r_[.32,.58,.82,.995,infer/extent]*extent, .022, extent))
                for length in lengths:
                    arc = seed.copy()
                    arc[10] = length/r
                    if crosses_hardware(arc):
                        continue
                    base = max(floor*1.12,kinetic+10.)
                    if incoming == "proton" and daughter == "pion":
                        base += 140.
                    parent_energies = np.unique(np.clip(base*np.asarray([1.,1.45,2.30]),
                          floor+10., .985*parent["energy"][-1]))
                    for incident in parent_energies:
                        first_range = .001*float(parent["range_at"](incident))
                        if first_range <= depth:
                            continue
                        before = np.r_[entrance,axial,np.zeros(3),first_range,depth/first_range,np.log(.065)]
                        if remainder(incoming,before,[(daughter,arc)]) < 0.:
                            continue
                        x = np.r_[before,arc[3:],np.log(model.response),np.log(max(1.,.15*model.total))]
                        if transport.hardware_margin(x) <= 1.e-6:
                            continue
                        score, _, _ = charge_state(transport,x,integrate=kernel)
                        if np.isfinite(score):
                            best.append((score,masses,x,transport))
    accepted = []
    for score,masses,x,transport in sorted(best,key=lambda p:-p[0]):
        if any(masses == old and x[12:15] @ p[12:15] > .993 and
               abs(x[9]*x[10]-p[9]*p[10]) < .034 for old,p in accepted):
            continue
        candidate = recoil_start(transport,x)
        if candidate is None or transport.hardware_margin(candidate) <= 1.e-6:
            continue
        accepted.append((masses,candidate))
        yield score,masses,candidate
        if len(accepted) == 7:
            break


class EntranceInteraction(AperturePath):
    """Profile a short entering interval inside the surveyed aperture."""

    def full(self, coordinates):
        x, jacobian, margin, derivative = super().full(coordinates)
        length = x[9] * x[10]
        length_derivative = x[10] * jacobian[9] + x[9] * jacobian[10]
        return (x, jacobian, np.r_[margin, length - .006, .175 - length],
                np.vstack([derivative, length_derivative, -length_derivative]))


def aperture_witness(choice, rows, reference, scale):
    """Look for a previously fitted bright path pointing back toward the entrance."""
    from replace_prompt_pulse import direct_paths

    port = Aperture()
    probe_cosine = np.cos(np.radians(20.))
    charge = choice.q
    for row in rows:
        if (row['count'] != 1 or '_template' not in row
                or point(row, choice.event) < reference - 35. * scale):
            continue
        if charge @ row['fractions']['prompt'][:, 1] < .65 * charge.sum():
            continue
        columns = row.get('_kept', row['_template'].core_groups)[0]
        paths = {**row.get('_wall_direct_geometry', {}), **direct_paths(row)}
        for index in columns:
            if index not in paths:
                continue
            kind, path = paths[index]
            if kind not in ('pion', 'proton') or not .25 < path[5] < probe_cosine:
                continue
            z = port.z - path[2]
            if -.5 <= z <= .02:
                back = path[:2] + z * path[3:5] / path[5]
                if back @ back < (3. * port.radius) ** 2:
                    return True
    return False


def fit_candidates(choice, particle):
    from beam_window_light import crosses_hardware
    from causal_track_geometry import refit
    from indirect_light import extend
    from joint_reaction import remainder
    from linked_pion_tracks import archived_paths
    from receiver_dispersion import rescore
    from simultaneous_turns import fit_joint
    from track_coordinates import coarse_search

    empty = np.empty((len(choice.model.active), 0))
    indices = np.zeros(0, dtype=int)
    no_other_light = (empty, empty, indices, indices, {}, 0, (), empty.T)
    proposals = nominate(choice)
    for _, parts, initial in starts(choice, particle, proposals):
        token = coarse_search.set(None)
        try:
            fit = fit_joint(choice, parts, initial, no_other_light, 'inelastic',
                            inelastic_chart=EntranceInteraction)
        finally:
            coarse_search.reset(token)
        if fit is None:
            continue
        timed = refit(choice, fit, 'inelastic', emission_times=True,
                      material_chart=EntranceInteraction, iterations=30)
        for raw in (fit, timed):
            if raw is None or raw['count'] != 1 or raw['_kept'] != ((3,),):
                continue
            parent, child = archived_paths(raw)
            if (any(crosses_hardware(path) for _, path in (parent, child))
                    or remainder(particle, parent[1], [child]) < 0.):
                continue
            for fitted in rescore(choice, [row for row in (raw, extend(choice, raw)) if row is not None]):
                if fitted['count'] == 1:
                    yield fitted, raw


def held_forecasts(choice, old, new, transport, scale):
    from causal_track_geometry import refit
    from indirect_light import extend
    from receiver_geometry_holdout import ReceiverLikelihood, receiver_folds

    model = choice.model
    assignments = receiver_folds(model.active, model.pos)
    likelihood = ReceiverLikelihood(choice)
    templates = [replace(row['_template'], amplitudes=row['_rates'].sum(0)) for row in (old, new)]
    weight = np.array([2., 2. * choice.time_weight])
    fixed, movable, agreement, other = [], [], [], []
    daughter = new['fractions']['prompt'][:, 1]
    previous = choice.receiver_weights
    try:
        for fold in np.unique(assignments):
            held = assignments == fold
            choice.receiver_weights = (~held).astype(float)
            a, b = [choice.fit(t, initial_clocks=row['clocks'], iterations=25)
                    for t, row in zip(templates, (old, new), strict=True)]
            local = refit(choice, transport, 'inelastic', emission_times=True,
                          material_chart=EntranceInteraction, iterations=26)
            if local is not None and '_wall_return_start' in new:
                local = extend(choice, local)
            if a is None or b is None or local is None or local['count'] not in (1, 2):
                return None
            score = likelihood(a)[held]
            fixed.append(float((likelihood(b)[held] - score).sum(0) @ weight))
            movable.append(float((likelihood(local)[held] - score).sum(0) @ weight))
            shares = local['fractions']['prompt'][:, 1:]
            cap = choice.q
            common = cap @ np.minimum(daughter[:, None], shares)
            dice = 2. * common / np.maximum(1.e-20, (cap @ daughter) + (cap @ shares))
            i = int(np.argmax(dice))
            agreement.append(float(dice[i]))
            other.append(max((r['gate_pmt_support'] for j, r in enumerate(local['neighborhoods'])
                              if j != i), default=0.))
    finally:
        choice.receiver_weights = previous
    if (sum(fixed) <= scale or sum(movable) <= scale or sum(g > np.log(2.) for g in movable) < 2
            or min(agreement) < .92 or max(other) >= 2. * choice.minimum):
        return None
    return dict(held_fixed=fixed, held_geometry=movable, daughter_agreement=agreement,
                other_pmt_support=other)


def matched_daughter_fits(choice, old, particle):
    """Refit the entrance interaction while keeping the incumbent nuisance light."""
    from beam_window_light import crosses_hardware
    from causal_track_geometry import refit
    from indirect_light import extend
    from joint_reaction import remainder
    from linked_pion_tracks import archived_paths
    from matched_elastic_light import matched_light
    from receiver_dispersion import rescore
    from simultaneous_turns import fit_joint

    seeds = sorted(fit_candidates(choice, particle), key=lambda pair: -point(pair[0], choice.event))
    if not seeds:
        return []
    soft = matched_light(old, replace_all=True, regenerate_wall=True)
    candidates = []
    for _, seed in seeds[:3]:
        parts, start = seed['_transport']
        fit = fit_joint(choice, parts, start, soft, 'inelastic', inelastic_chart=EntranceInteraction)
        if fit is None or fit['_kept'] != ((3,),):
            continue
        timed = refit(choice, fit, 'inelastic', emission_times=True,
                      material_chart=EntranceInteraction, iterations=32)
        if timed is None or timed['_kept'] != ((3,),):
            continue
        parent, child = archived_paths(timed)
        if (any(crosses_hardware(path) for _, path in (parent, child))
                or remainder(particle, parent[1], [child]) < 0.):
            continue
        rows = [row for row in (timed, extend(choice, timed)) if row is not None and row['count'] == 1]
        candidates.extend((row, timed) for row in rescore(choice, rows))
    return candidates


def supported_daughter(choice, old, candidates, nominal, scale):
    """Compare the same entrance hypothesis against either one or two reported rings."""
    from calibrated_receiver_review import interleaving, profile
    from within_module_pattern import measure

    merge = old['count'] == 2
    cap = choice.q if merge else np.minimum(choice.q, 2.)
    before = old['fractions']['prompt'][:, 1:] if merge else old['fractions']['prompt'][:, 1]
    mass = cap @ before
    total = cap.sum()
    modules = choice.event.pmt_ids // 100
    reference_transfer = None
    reference_pattern = None
    for row, transport in sorted(candidates, key=lambda pair: -point(pair[0], choice.event)):
        gain = point(row, choice.event) - nominal
        if gain <= 4. * scale:
            break
        charge = row['charge_by_module'] - old['charge_by_module']
        time = row['joint_by_module'] - old['joint_by_module'] - charge
        raw = 2. * (charge + choice.time_weight * time)
        if (charge.sum() <= scale or time.sum() <= (scale if merge else .5 * scale)
                or raw.sum() - raw.max(initial=0.) <= 3. * scale):
            continue

        if merge:
            signal = row['fractions']['prompt'][:, 1:2]
            retained = (cap @ np.minimum(before, signal)) / np.maximum(1.e-20, mass)
            if min(retained) < .86 or (cap @ signal)[0] < .70 * total:
                continue
            details = dict(retained_capped=retained.tolist())
        else:
            signal = row['fractions']['prompt'][:, 1]
            retained = (cap @ np.minimum(before, signal)) / mass
            added = cap * np.maximum(0., signal - before)
            per_module = np.bincount(modules, weights=added)
            effective = added.sum() ** 2 / max(1.e-20, per_module @ per_module)
            if (retained < .90 or cap @ signal < .5 * total
                    or added.sum() < 2. * choice.minimum or effective < 3.):
                continue
            details = dict(retained_capped=[float(retained)], recovered_capped_pe=float(added.sum()),
                           effective_modules=float(effective))
        if merge and reference_pattern is None:
            reference_pattern = measure(choice, old)
        if reference_transfer is None:
            sensors = choice.model.active
            layouts = interleaving(choice.model), (sensors // 100 + sensors % 100) % 2
            reference_transfer = profile(choice, old, layouts)
        if merge:
            revised_pattern = measure(choice, row)
            if reference_pattern is None or revised_pattern is None:
                continue
            dq, dj = np.subtract(revised_pattern, reference_pattern)
            local = 2. * (dq + choice.time_weight * (dj - dq))
            if local.sum() - local.max(initial=0.) <= scale:
                continue
        transfer = raw.sum() + profile(choice, row, layouts) - reference_transfer
        if min(transfer) <= 2. * scale:
            continue
        held = held_forecasts(choice, old, row, transport, scale)
        if held is None or (not merge and min(held['held_fixed'] + held['held_geometry']) <= 0.):
            continue

        details.update(held, score_gain=float(gain), receiver_transfer=transfer.tolist())
        family = 'early_aperture_daughter_' if merge else 'oblique_aperture_partition_'
        return [dict(row, label=family + row['label'], early_aperture_daughter=details)]
    return []


def compare(choice, rows, particle):
    """Prefer a resolved single daughter only with independent charge and time support."""
    from charge_time_merge import independently_illuminated

    if particle not in ('pion', 'proton') or not rows or choice.q.sum() < 12. * choice.minimum:
        return []
    event = choice.event
    old = max(rows, key=lambda row: point(row, event))
    if '_template' not in old or old.get('resolved_ring_credit') or old.get('visible_charge_credit'):
        return []
    nominal = point(old, event)
    scale = np.log(max(2, len(choice.q)))
    if old['count'] == 1 and '_rates' in old:
        cap = np.minimum(choice.q, 2.)
        mass = cap @ old['fractions']['prompt'][:, 1]
        total = cap.sum()
        if total < 12. * choice.minimum or mass < 3. * choice.minimum or 3. * mass > total:
            return []
        candidates = matched_daughter_fits(choice, old, particle)
    else:
        if (choice.q.sum() < 24. * choice.minimum or old['count'] != 2 or '_transport' in old
                or independently_illuminated(old, (0, 1), event, choice.q)):
            return []
        if not aperture_witness(choice, rows, nominal, scale):
            return []
        candidates = fit_candidates(choice, particle)
    return supported_daughter(choice, old, candidates, nominal, scale)
