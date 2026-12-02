"""Compare the hadronic and electromagnetic interpretations of the same light ridge."""
from dataclasses import replace

import numpy as np

from conversion_cascade_fit import spectrum
from conversion_light import response
from local_interaction import direction_chart
from material import material
from simultaneous_turns import point


def omit(trial, columns, dimensions):
    t = trial['_template']
    keep = np.setdiff1d(np.arange(len(t.amplitudes)), columns)
    old_to_new = {int(c): j for j, c in enumerate(keep)}
    shape = trial['_rates'][:, keep]
    amps, ag = np.unique(t.intensity_groups[keep], return_inverse=True)
    timers, tg = np.unique(t.time_groups[keep[1:] - 1], return_inverse=True)
    def remap(group):
        return tuple(old_to_new[int(c)] for c in group)
    groups = tuple(remap(g) for g in trial.get('_kept', t.core_groups)
                   if all(int(c) in old_to_new for c in g))
    limits = {j: t.limits[a] for j, a in enumerate(amps) if a in t.limits}
    temp = replace(t, label='ridge_base', shapes=t.shapes[keep], amplitudes=shape.sum(0),
                   center=t.center[:, keep[1:] - 1], intensity_groups=ag, time_groups=tg,
                   core_groups=groups, limits=limits, dimensions=t.dimensions - dimensions)
    old = dict(_template=temp, _rates=shape, label='ridge_base', count=len(groups),
               clocks=np.asarray(trial['clocks'])[timers], _kept=groups,
               scattering_cost=trial.get('scattering_cost', 0.))
    from observable_electron_turns import electron_fields
    old['_electron_paths'] = [(remap(g), p) for _, g, p in electron_fields(trial)
                              if all(int(c) in old_to_new for c in g)]
    if '_transport' in trial and min(columns) >= 1 + 2 * len(trial['_transport'][0]):
        old['_transport'] = trial['_transport']
        if '_hard_dimension' in trial:
            old['_hard_dimension'] = trial['_hard_dimension']
    return old


def starts(choice, records, origins, calibration):
    from optical_calorimeter import energy_yield
    from cascade_visible_light import material_table
    from wctering.seeding.coherent_timing import C
    water = material('electron')
    floor = water['energy_at'](water['margin_mm'])
    es, _, _, _, _, _, shift = spectrum()
    eg, _, light = energy_yield()
    clock_moments = material_table()[-1].mean(0)[1]
    ranked = {}
    for r in records:
        t = r.get('_template')
        if t is None or not r['count']:
            continue
        available = []
        for group in r.get('_kept', t.core_groups):
            if len(group) != 1:
                continue
            c = group[0]
            columns = np.flatnonzero(t.intensity_groups == t.intensity_groups[c])
            if 0 in columns or set(columns) != set(1 + np.flatnonzero(t.time_groups == t.time_groups[c-1])):
                continue
            desc = r.get('_ridge_paths', {}).get(int(c))
            shape = t.shapes[c].tobytes()
            if desc is not None:
                species, path, dim = desc
                if species != 'electron':
                    continue
                e = float(water['energy_at'](1000. * path[9]))
                axis = path[3:6]
                pos = path[:3] + .001 * np.interp(e, es, shift) * axis
                clock_delay = np.interp(e, es, clock_moments.mean(1)) / C
            elif shape in origins:
                geom, i = origins[shape]
                axis = np.asarray(geom['axes'][i])
                acceptance, length = calibration[shape]
                pos = .001 * np.asarray(geom['vertices'][i]) + .5 * length * axis
                e = float(np.interp(r['_rates'][:, c].sum() / max(acceptance, 1.e-30), light, eg))
                dim = 8 + int(length > .0001 and ('optical_' in t.label or 'ridges_' in t.label))
                clock_delay = .5 * length * 1000. / C
            else:
                continue
            if e <= floor:
                continue
            clock = r['clocks'][t.time_groups[c-1]] + clock_delay
            available.append((columns, dim, dict(position=pos, axis=axis, energy=e, clock=clock)))
        if available:
            key = r['count']
            value = point(r, choice.event)
            if key not in ranked or value > ranked[key][0]:
                ranked[key] = value, r, available
    energy, cosine, density, *_ = spectrum()
    m = choice.model
    table = np.ascontiguousarray(density.sum(0))
    modes = []
    for _, r, available in ranked.values():
        for columns, dim, spot in available:
            old = omit(r, columns, dim)
            t = old['_template']
            timers = t.center + old['clocks'][t.time_groups]
            axis = spot['axis']
            x = np.r_[spot['position'], 0., 0., np.log(np.clip(spot['energy'], energy[0], energy[-1])), spot['clock'], 0., 0.]
            field, wave, _, _ = response(x, axis, direction_chart(axis), m.pos*.001, m.normals, energy, cosine, table, m.response)
            rates = np.column_stack([old['_rates'], field])
            ll = m.obs.score(rates.sum(1), m.ix)[0]
            jt = choice.selection.score(rates, np.column_stack([timers, wave]))[0].sum()
            score = 2*((1-choice.time_weight)*ll + choice.time_weight*jt) - (t.dimensions + len(old['clocks']) + 7)*np.log(max(2,len(m.ix))) - old['scattering_cost']
            modes.append((score, old, spot))
    return sorted(modes, key=lambda row: -row[0])


def compare(choice, records, origins, calibration):
    from conversion_cascade_fit import fit
    ranked = starts(choice, records, origins, calibration)
    best = []
    for _, old, spot in ranked:
        if any(np.linalg.norm(spot['position'] - prev['position']) < .08 and
               spot['axis'] @ prev['axis'] > .985 for prev, _ in best):
            continue
        best.append((spot, old))
        if len(best) == 2:
            break
    out = []
    for spot, old in best:
        shower = fit(choice, old, spot)
        if shower is not None:
            out.append(shower)
    return out
