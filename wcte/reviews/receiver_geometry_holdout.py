"""Test a competing bright ring by refitting the transport on separate mPMT groups."""

from dataclasses import replace

import numpy as np


def receiver_folds(ids, positions, count=3):
    """Place neighboring surveyed modules in different parts of the fit."""
    modules, inverse = np.unique(ids // 100, return_inverse=True)
    centers = np.vstack([positions[inverse == i].mean(0) for i in range(len(modules))])
    rng = np.random.default_rng(172079)
    remaining = np.arange(len(modules))
    folds = np.empty(len(modules), dtype=int)
    while len(remaining):
        distance = np.linalg.norm(centers[remaining] - centers[remaining[0]], axis=1)
        nearest = np.argsort(distance, kind='stable')[:count]
        folds[remaining[nearest]] = rng.permutation(count)[:len(nearest)]
        remaining = np.delete(remaining, nearest)
    return folds[inverse]


def refit_geometry(choice, row):
    from causal_track_geometry import refit
    from entrance_track import Aperture
    from linked_pion_tracks import SurveyedInelasticPath, archived_paths

    if '_transport' not in row:
        return None
    paths = archived_paths(row)
    if not 1 <= len(paths) <= 3 or any(np.linalg.norm(path[6:9]) > .012 for _, path in paths):
        return None
    family = row['label']
    mode = 'inelastic'
    if len(paths) > 1 and len({kind for kind, _ in paths}) == 1:
        if 'timed_oxygen' in family:
            mode = 'oxygen'
        elif 'timed_hydrogen' in family:
            mode = 'hydrogen'
    port = Aperture()
    origin = paths[0][1][:3]
    chart = None
    if mode == 'inelastic' and abs(origin[2] - port.z) < .012 and origin[:2] @ origin[:2] < port.radius**2:
        chart = SurveyedInelasticPath
    fitted = refit(choice, row, mode, emission_times=True, material_chart=chart, iterations=20)
    return fitted if fitted is not None and fitted['count'] == row['count'] else None


class ReceiverLikelihood:
    def __init__(self, choice):
        import receiver_dispersion

        if receiver_dispersion._kernel is None:
            receiver_dispersion._kernel = receiver_dispersion.build()
        receiver = choice.selection
        obs = receiver.obs
        scale = receiver_dispersion.GAIN_CONCENTRATION
        coefficient = receiver_dispersion.shifted_coefficients(obs, scale)
        self.evaluate = receiver_dispersion._kernel
        self.args = (receiver.hit, receiver.time, *receiver.gate, receiver.width,
                     obs.offsets, coefficient, obs.r, obs.p2)
        self.scale = scale

    def __call__(self, hypothesis):
        template = hypothesis['_template']
        phases = template.center + np.asarray(hypothesis['clocks'])[template.time_groups]
        charge, joint = self.evaluate(*self.args, hypothesis['_rates'], phases, self.scale)
        return np.column_stack([charge, joint - charge])


def profile_predictions(choice, row, folds, likelihood):
    template = replace(row['_template'], amplitudes=row['_rates'].sum(0))
    geometry = refit_geometry(choice, row)
    if geometry is None:
        return None
    full = likelihood(geometry).sum(0)
    if 2. * (full - likelihood(row).sum(0)) @ np.array([1., choice.time_weight]) < -4. * np.log(max(2, len(choice.q))):
        return None
    fixed, movable = [], []
    try:
        for side in np.unique(folds):
            held = folds == side
            choice.receiver_weights = (~held).astype(float)
            local = choice.fit(template, initial_clocks=row['clocks'], iterations=24)
            geometry = refit_geometry(choice, row)
            if local is None or geometry is None:
                return None
            fixed.append(likelihood(local)[held].sum(0))
            movable.append(likelihood(geometry)[held].sum(0))
    finally:
        choice.receiver_weights = None
    return full, np.array(fixed), np.array(movable)


def compare(choice, rows):
    from light_competition import Competition
    from simultaneous_turns import point
    from visible_charge_comparison import added_ring

    event = choice.event
    incumbent = max(rows, key=lambda r: point(r, event))
    n = incumbent['count']
    if (n not in (1, 2) or '_transport' not in incumbent or incumbent.get('resolved_ring_credit')
            or incumbent.get('visible_charge_credit') or incumbent.get('electron_turn_posterior')):
        return []
    threshold = np.log(max(2, len(choice.q)))
    original = point(incumbent, event)
    cap = np.minimum(choice.q, 2.)
    before = incumbent['fractions']['prompt']
    candidates = []
    for row in rows:
        if row['count'] != n + 1 or '_transport' not in row or '_template' not in row:
            continue
        gap = point(row, event) - original
        if gap <= -2. * threshold:
            continue
        new = added_ring(before, row['fractions']['prompt'], cap, event.pmt_ids // 100)
        if (new is None or new['weakest_retention'] < .93 or new['fresh_share'] < .5
                or new['fresh_capped_pe'] < choice.minimum or new['effective_modules'] < 3.
                or new['fresh_dominant_pmts'] < .5 * choice.minimum):
            continue
        difference = row['charge_by_module'] - incumbent['charge_by_module']
        timing = row['joint_by_module'] - incumbent['joint_by_module'] - difference
        raw = 2. * (difference + choice.time_weight * timing)
        if raw.sum() - raw.max(initial=0.) > 0.:
            candidates.append((gap, row, new))
    if not candidates:
        return []

    # Training masks are confined to this comparison. The reported event
    # retains the original calibrated charge allocation and readout geometry.
    local = Competition(event, choice.model, prompt=True, module_charge=True, primary_models={})
    local.fast_prompt = True
    local.retain_transport = True
    local.minimum = choice.minimum
    local.time_weight = choice.time_weight
    folds = receiver_folds(local.model.active, local.model.pos)
    likelihood = ReceiverLikelihood(local)
    reference = profile_predictions(local, incumbent, folds, likelihood)
    if reference is None:
        return []
    weight = np.array([2., 2. * local.time_weight])
    for gap, row, visible in sorted(candidates, key=lambda item: -item[0])[:1]:
        alternative = profile_predictions(local, row, folds, likelihood)
        if alternative is None:
            continue
        full, fixed, fitted = (a - b for a, b in zip(alternative, reference, strict=True))
        held = fitted @ weight
        predictive = gap + held.sum() - full @ weight
        if (min(fixed @ weight) <= 0. or min(held) <= np.log(2.) or min(fitted[:, 0]) <= 0.
                or fitted[:, 1].sum() <= 0. or predictive <= threshold):
            continue
        credit = min(2. * threshold, predictive - gap)
        return [dict(row, label='receiver_geometry_holdout_' + row['label'],
                     resolved_ring_credit=row.get('resolved_ring_credit', 0.) + credit,
                     resolved_ring_evidence=dict(full_score_gap=gap, predictive_gain=float(predictive),
                                                 held_out=held.tolist(), **visible))]
    return []
