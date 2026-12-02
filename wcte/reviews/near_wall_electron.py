"""Test short, independently observed electron contours near the detector wall."""

import numpy as np

from beam_window_light import crosses_hardware
from finite_daughter import geometry_fit
from matched_light_fields import background_blocks, counted
from physical_pulse import wavefront
from receiver_dispersion import rescore
from replace_prompt_pulse import incompatible_with_entry, without_pulse
from residual_charged_track import trial_seed
from retained_section_lepton import compare as short_lepton
from shared_residual_ring import reconcile
from simultaneous_turns import point
from source import trajectory
from value_only_receiver import receiver_values
from visible_charge_comparison import added_ring


def close_to_receivers(path, positions):
    """Check the track's visible interval against the surveyed receivers."""
    centers = trajectory(path, np.linspace(0., 1., 5))[0]
    displacements = centers[:, None, :] - positions[None, :, :]
    # One mPMT housing diameter is 0.5 m.
    return np.min(np.sum(displacements**2, axis=2)) < 500.**2


def nominate(choice, incumbent, records, capped, background):
    minimum = choice.minimum
    positions = choice.event.pmt_positions_mm
    for row in records:
        paths = row.get('_ridge_paths')
        if not paths or row is incumbent or not row['count'] or '_template' not in row:
            continue
        groups = counted(row)
        if len(groups) != row['count']:
            continue
        fractions = row['fractions']['prompt'][:, 1:]
        for group, assigned in zip(groups, fractions.T, strict=True):
            fresh = np.minimum(assigned, background)
            residual = capped * fresh
            if residual.sum() < 2.*minimum or np.count_nonzero(fresh >= .5) < minimum:
                continue
            if choice.model.q @ fresh < 4.*minimum:
                continue
            for column in group:
                if column not in paths:
                    continue
                kind, path, _ = paths[column]
                if kind != 'electron' or path[10] < .9999:
                    continue
                if not close_to_receivers(path, positions[fresh >= .5]):
                    continue
                template = row['_template']
                clock = row['clocks'][template.time_groups[column-1]]
                yield residual.sum(), path, clock, row['_rates'][:, column].sum(), residual


def compare(choice, incumbent, records):
    """Replace an uncounted pulse only when supported beyond its brightest module."""
    if incumbent['count'] not in (1, 2) or '_template' not in incumbent:
        return []
    model = choice.model
    before = incumbent['fractions']['prompt']
    capped = np.minimum(model.q, 2.)
    background = before[:, 0]
    minimum = choice.minimum
    if capped @ background < 3.*minimum:
        return []
    blocks = list(background_blocks(incumbent))
    if not blocks:
        return []
    proposed = sorted(nominate(choice, incumbent, records, capped, background),
                      key=lambda value: -value[0])
    if not proposed:
        return []
    rates = incumbent['_rates'][model.ix]
    total = np.maximum(1.e-20, rates.sum(1))
    scenes, compared, output = {}, [], []
    for _, path, clock, amount, residual in proposed:
        if any(np.linalg.norm(path[:3]-previous[:3]) < .07 and path[3:6] @ previous[3:6] > .986
               for previous in compared):
            continue
        strength, block = max(((residual @ (rates[:, item.columns].sum(1)/total), item) for item in blocks),
                              key=lambda value: value[0])
        if strength <= 1.:
            continue
        compared.append(path)
        key = tuple(block.columns)
        if key not in scenes:
            scenes[key] = without_pulse(choice, incumbent, block)
        fit = refit(choice, incumbent, scenes[key], path, clock, amount)
        if fit is not None:
            output.append(fit)
        if len(compared) >= 2:
            break
    return output


def refit(choice, incumbent, scene, path, clock, amount):
    if scene is None:
        return None
    model = choice.model
    radiation = receiver_values(model.pos, model.normals, path, 8, 'electron')[0]
    if radiation.sum() <= 1.e-15:
        return None
    arrival = wavefront(model.pos, model.normals, path, 'electron', order=8)[0][0]
    mode = (0., {}, radiation/radiation.sum(), amount, arrival)
    ready = trial_seed(choice, scene, mode, initial_clock=clock)
    if ready is None:
        return None
    start, column, _ = ready
    row = geometry_fit(choice, start, column, 'electron', path, True, keep_clocks=True)
    if row is None or row['count'] != incumbent['count']+1 or crosses_hardware(row['daughter_path']):
        return None
    row = reconcile(choice, row)
    if row['count'] != incumbent['count']+1:
        return None
    before, after = incumbent['fractions']['prompt'], row['fractions']['prompt']
    charge = model.q
    capped = np.minimum(charge, 2.)
    module = choice.event.pmt_ids//100
    evidence = added_ring(before, after, charge, module)
    i = evidence['index']
    minimum = choice.minimum
    if (evidence['weakest_retention'] < .90 or evidence['fresh_share'] < .80
            or evidence['fresh_capped_pe'] < 2.*minimum or evidence['fresh_dominant_pmts'] < minimum
            or evidence['fresh_raw_pe'] < 4.*minimum):
        return None
    fresh = np.minimum(after[:, 1+i], np.maximum(0., before[:, 0]-after[:, 0]))
    spread = np.bincount(module, weights=capped*fresh)
    if spread.sum()**2 < 3.*(spread@spread) or spread.sum()-spread.max() < minimum:
        return None
    if (not close_to_receivers(row['daughter_path'], choice.event.pmt_positions_mm[fresh >= .5])
            or incompatible_with_entry(choice, incumbent, row, column, i)):
        return None
    scored, = rescore(choice, [row])
    score = point(scored, choice.event)
    dq = scored['charge_by_module'] - incumbent['charge_by_module']
    dj = scored['joint_by_module'] - incumbent['joint_by_module']
    gained = 2.*(.65*dq+.35*dj)
    margin = np.log(max(2, len(capped)))
    if score-point(incumbent, choice.event)-max(0., gained.max()) < margin:
        return None
    soft = short_lepton(choice, incumbent, start, column, row, evidence)
    if soft is None:
        return None
    soft, = rescore(choice, [soft])
    if score-point(soft, choice.event) < margin:
        return None
    return dict(scored, label='near_wall_stopping_electron')
