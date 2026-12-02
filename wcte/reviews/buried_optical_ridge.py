"""Test a finite charged trajectory at an uncounted coherent optical ridge."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from finite_daughter import geometry_fit, interrupted_electron, seeds
from prompt_ownership import ownership
from simultaneous_turns import point
from visible_charge_comparison import added_ring, qualified


# A crowded fit has more ways to explain an apparent extra ring. Require
# support across twice as many effective detector modules in that case.
CROWDED_MINIMUM_MODULES = 6.


def compare_stopping_light(choice, leader, column, direct, soft, evidence):
    """Credit a strong direct contour when bounded light cannot explain it."""
    from receiver_dispersion import rescore

    minimum=choice.minimum
    if (soft is None or evidence['effective_modules']<4. or evidence['weakest_retention']<.9
            or evidence['fresh_capped_pe']<2.*minimum or evidence['fresh_raw_pe']<5.*minimum
            or evidence['support']<3.*minimum):
        return direct, []
    direct, soft=rescore(choice,[direct,soft])
    score=point(direct,choice.event)
    reach=2.*np.log(max(2.,len(choice.q)))
    if not 0.<point(leader,choice.event)-score<reach:
        return direct, []
    kind=direct['daughter_particle']
    controls=[soft]
    if kind!='electron':
        trial=geometry_fit(choice,leader,column,kind,direct['daughter_path'],True,below_margin=True)
        if trial is not None and trial['count']==leader['count']:
            controls.extend(rescore(choice,[trial]))
    stopped=max(point(row,choice.event) for row in controls)
    margin=score-stopped
    if margin<=reach:
        return direct, controls[1:]
    # Bound the preference by the score cost of two free source coordinates.
    credit=min(reach,margin-reach)
    direct.update(visible_charge_credit=float(credit),
                  visible_charge_evidence=dict(evidence, stopping_light_score=float(stopped),
                                               uncredited_score=float(score)))
    return direct, controls[1:]


def unbound_fields(leader, origins):
    template = leader.get('_template')
    if template is None or leader['count'] == 0 or len(template.amplitudes) >= 63:
        return []
    counted = {column for group in leader.get('_kept', template.core_groups) for column in group}
    return [(column, origins[template.shapes[column].tobytes()])
               for column in range(1, len(template.shapes))
               if column not in counted and template.shapes[column].tobytes() in origins
               and np.count_nonzero(template.intensity_groups == template.intensity_groups[column]) == 1
               and np.count_nonzero(template.time_groups == template.time_groups[column - 1]) == 1]


def compare(choice, leader, origins):
    columns = unbound_fields(leader, origins)
    if not columns:
        return []
    template = leader['_template']
    model, selection = choice.model, choice.selection
    rates = leader['_rates'][model.ix]
    times = template.center + np.asarray(leader['clocks'])[template.time_groups]
    masks = np.asarray([1 << column for column, _ in columns], dtype=np.int64)
    shares, present = ownership(selection.time, selection.gate, rates, times[model.ix],
                               selection.width[model.ix], model.obs.offsets, model.obs.coefficients, masks)
    modules = choice.event.pmt_ids // 100
    minimum_modules = CROWDED_MINIMUM_MODULES if leader['count'] >= 3 else 3.
    charge = model.q
    cap = np.minimum(charge, 2.)
    before = leader['fractions']['prompt']
    candidates = []
    for index, (column, geometry) in enumerate(columns):
        if present[:, index].sum() < 2. * choice.minimum:
            continue
        fresh = np.minimum(before[:, 0], shares[:, column])
        mass = float(cap @ fresh)
        module_pe = np.bincount(modules, weights=charge * fresh)
        if mass >= choice.minimum and module_pe.sum()**2 >= 3. * (module_pe @ module_pe):
            candidates.append((mass, column, geometry))
    out = []
    for _, column, geometry in sorted(candidates, key=lambda row: -row[0])[:1]:
        starts = seeds(choice, leader, column, geometry)
        preferred = {}
        for _, species, path, stopping in starts:
            preferred.setdefault(species, (path, stopping))
        options = []
        for species, (path, stopping) in list(preferred.items())[:2]:
            trial = geometry_fit(choice, leader, column, species, path, stopping)
            if trial is not None:
                options.append(trial)
                electron = interrupted_electron(choice, leader, column, trial)
                if electron is not None:
                    options.append(electron)
        recovered = []
        for trial in options:
            if trial['count'] != leader['count'] + 1:
                continue
            evidence = added_ring(before, trial['fractions']['prompt'], charge, modules)
            support = trial['neighborhoods'][evidence['index']]['gate_pmt_support']
            if evidence['effective_modules'] >= minimum_modules and qualified(evidence, support, choice.minimum):
                trial['label'] = 'buried_optical_ridge_' + trial['label']
                recovered.append((trial,dict(evidence,support=support)))
        below = None
        if recovered and 'electron' in preferred:
            # A localized low-energy electron can have many measured PMTs.
            # Compare its physical light in the same slot before counting it.
            path, _ = preferred['electron']
            below = geometry_fit(choice, leader, column, 'electron', path, True, below_margin=True)
            if below is not None and below['count']==leader['count']:
                out.append(below)
            else:
                below = None
        for trial,evidence in recovered:
            estimate, alternatives=compare_stopping_light(choice,leader,column,trial,below,evidence)
            out.extend([estimate,*alternatives])
    return out


def compare_nearby(choice, leader, origins, records):
    """Try a direct-light fit when a reflected field ties the candidate clocks."""
    result = compare(choice, leader, origins)
    if result or not leader['count'] or '_reflected_parents' not in leader:
        return result
    baseline=point(leader, choice.event)
    reach=np.log(max(2., len(choice.q)))
    viable=[row for row in records if row['count']==leader['count'] and '_reflected_parents' not in row
            and point(row, choice.event)>baseline-reach and unbound_fields(row, origins)]
    cap=np.minimum(choice.model.q,2.)
    before=leader['fractions']['prompt']
    old=before[:,1:]
    mass=cap @ old
    for rival in sorted(viable,key=lambda row:-point(row, choice.event))[:2]:
        predicted=rival['fractions']['prompt'][:,1:]
        overlap=np.einsum('ijk,i->jk',np.minimum(old[:,:,None],predicted[:,None,:]),cap)
        old_row,new_row=linear_sum_assignment(-overlap)
        if np.any(overlap[old_row,new_row]<.85*mass[old_row]):
            continue
        challenger=compare(choice,rival,origins)
        kept=[]
        for row in challenger:
            if row['count']==leader['count']+1:
                evidence=added_ring(before,row['fractions']['prompt'],choice.model.q,choice.event.pmt_ids//100)
                support=row['neighborhoods'][evidence['index']]['gate_pmt_support']
                if qualified(evidence,support,choice.minimum) and evidence['weakest_retention']>=.85:
                    row['label']='matched_direct_light_'+row['label']
                    kept.append(row)
        if kept:
            kept.extend(row for row in challenger if row['count']==leader['count'])
            return kept
    return result
