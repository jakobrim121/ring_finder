"""Tie elastic ranges within a species and fit species changes as nuclear reactions."""

from functools import partial

import numpy as np

from conservation import ELECTRON, ISOBARS, U
from elastic_changes import water_recoil
from indirect_light import extend as wall_return
from inelastic_path import InelasticPath
from material import material
from matched_elastic_light import matched_light
from simultaneous_turns import fit_joint, nuisance, point


class MixedMaterialPath(InelasticPath):
    def __init__(self, model, start, *, hydrogen=False, free_vertex=None):
        super().__init__(model, start)
        self.parts = model.particles
        self.ranges = np.asarray(model.bounds)[9:-2:9]
        self.water = [material(p) for p in self.parts]
        self.target = material('proton')['mass'] if hydrogen else ISOBARS[16][0] * U - 8. * ELECTRON
        self.repeat = [j for j, (a, b) in enumerate(zip(self.parts, self.parts[1:]), start=1)
                       if a == b and j != free_vertex]
        self.unconstrained = self.initial.copy()
        self.free = np.ones(len(self.initial), dtype=bool)
        self.free[7 + 4 * np.asarray(self.repeat, dtype=int)] = False
        self.initial = self.initial[self.free]
        self.bounds = self.bounds[self.free]

    def full(self, coordinates):
        values = self.unconstrained.copy()
        values[self.free] = coordinates
        original, slopes, _, _ = super().full(values)
        state = original.copy()
        jacobian = slopes[:, self.free]
        for j in self.repeat:
            start = 3 + 9 * j
            previous = start - 9
            r, frac = state[previous + 6:previous + 8]
            dr, df = jacobian[previous + 6:previous + 8]
            before = state[previous:previous + 3]
            after = state[start:start + 3]
            align = before @ after
            d_align = before @ jacobian[start:start + 3] + after @ jacobian[previous:previous + 3]
            right, d_range, d_cos = water_recoil(self.water[j], self.target, r * (1. - frac), align)
            state[start + 6] = right
            jacobian[start + 6] = d_range * ((1. - frac) * dr - r * df) + d_cos * d_align
        distance = state[9:-2:9]
        delta = jacobian[9:-2:9]
        return state, jacobian, np.r_[distance - self.ranges[:, 0], self.ranges[:, 1] - distance], np.vstack([delta, -delta])


def compare(choice, records):
    leader = max(records, key=lambda r: point(r, choice.event))
    if leader['count'] not in (1, 2):
        return []
    score = point(leader, choice.event)
    start = {}
    for row in records:
        if '_transport' not in row or not 2 <= row['count'] <= 4:
            continue
        particles, state = row['_transport']
        if len(particles) < 3 or len(set(particles)) != 2 or set(particles) != {'pion', 'proton'}:
            continue
        if not any(a == b for a, b in zip(particles, particles[1:])):
            continue
        soft = nuisance(row)
        if soft is None:
            continue
        q = point(row, choice.event)
        key = tuple(particles)
        if q >= score - 12. * np.log(max(2., len(choice.q))) and (key not in start or q > start[key][0]):
            start[key] = q, state, soft
    tested = []
    ranked = sorted(start.items(), key=lambda pair: -pair[1][0])[:2]
    for particles, (_, state, soft) in ranked:
        trial = fit_joint(choice, particles, state, soft, True, elastic_chart=MixedMaterialPath)
        if trial is not None and trial['count'] >= 2:
            trial['label'] = 'mixed_material_elastic_chain'
            tested.append(trial)
    if leader['count'] == 1 and ranked:
        particles, (_, state, _) = ranked[0]
        soft = matched_light(leader)
        if soft is not None:
            trial = fit_joint(choice, particles, state, soft, True, elastic_chart=MixedMaterialPath)
            if trial is not None and trial['count'] >= 2:
                trial['label'] = 'mixed_material_elastic_chain_with_retained_light'
                tested.append(trial)
    if tested:
        option = max(tested, key=lambda r: point(r, choice.event))
        reflected = wall_return(choice, option)
        if reflected is not None and reflected['count'] >= 2:
            tested.append(reflected)
        if score - point(option, choice.event) <= np.log(max(2., len(choice.q))):
            from causal_track_geometry import refit

            particles, params = option['_transport']
            _, nomination, _ = start[tuple(particles)]
            repeat = [j for j, (a, b) in enumerate(zip(particles, particles[1:]), start=1) if a == b]
            charts = [('oxygen', MixedMaterialPath), ('hydrogen', partial(MixedMaterialPath, hydrogen=True))]
            if len(repeat) > 1:
                # An inelastic same-species junction has independent ranges.
                # Start with the contact moved most by the elastic constraints.
                index = max(repeat, key=lambda j: abs(np.log(params[9 + 9*j] / nomination[9 + 9*j])))
                charts.append(('one_inelastic_contact', partial(MixedMaterialPath, free_vertex=index)))
            continued = []
            for family, chart in charts:
                timed = refit(choice, option, 'mixed_material_' + family, material_chart=chart)
                if timed is not None and timed['count'] >= 2:
                    continued.append((timed,family,chart))
                    tested.append(timed)
                    reflected = wall_return(choice, timed)
                    if reflected is not None and reflected['count'] >= 2:
                        tested.append(reflected)
            if continued:
                lead, family, chart = max(continued,key=lambda r:point(r[0],choice.event))
                exact = refit(choice,lead,'mixed_material_'+family,material_chart=chart,emission_times=True)
                if exact is not None and exact['count']>=2:
                    tested.append(exact)
                    reflected = wall_return(choice,exact)
                    if reflected is not None and reflected['count']>=2:
                        tested.append(reflected)
    return tested
