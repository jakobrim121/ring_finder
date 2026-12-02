"""Compare the measured light of alternate multiplicities after finite-track refinement."""

import numpy as np

from calibrated_count_review import supported_shares
from light_competition import Competition
from light_model_bank import measured_bank
from wcte.counting import optical_sources_resolved, track_counting
from wctering.seeding.beam_count import module_samples


def review(captured, prediction, original, particle):
    from coupled_model import Model
    from merged_charge_support import lost_ring_signal, preserves_distributed_light
    from short_kink import matched
    from value_seed_beam_candidate import fit
    from wctering.likelihood.geometry import common_background
    from wctering.seeding.beam_count import beam_cones

    event, prepared, bank = (captured[k] for k in ("event", "detail", "bank"))
    incumbent = prediction["fractions"].shape[1] - 1
    report = dict(applied=False)
    if not incumbent or "1" not in bank or not event.timing_selection.get("prompt_window_ns"):
        return prediction, report
    if len(np.unique(event.pmt_ids)) != len(event.pmt_ids):
        return prediction, dict(report, reason="repeated PMT readouts")
    bg = common_background(np.asarray(bank["1"]["vertices"][0]))
    model = Model(event.pmt_ids, event.charges_pe, bg, ("muon",), 4, 2)
    choice = Competition(event, model, prompt=True, module_charge=True)
    trials, optics, _, notes = measured_bank(choice, prepared, bank, original, incumbent, deep=True)
    if notes:
        report["candidate_failures"] = notes
    beam, state, _, rec = fit(event, bg, particle, budget=56, delta_scale=0.)
    if beam is not None and rec["count"] == 1:
        beam_trial = matched(choice, beam, state, ((0,),), "finite_beam")
        if beam_trial is not None:
            trials.append(beam_trial)
        family = {len(template.core_groups): (geometry, template) for _, geometry, template in optics}
        for template in beam_cones(choice, beam, state, family):
            if (t := choice.fit(template)) is not None:
                trials.append(t)
    rules = track_counting.get()
    fits = []
    for trial in trials:
        areas = trial["neighborhoods"]
        if not areas or min(n["gate_pmt_support"] for n in areas) < rules.min_track_pmts:
            continue
        g = trial.get("geometry")
        if g and not optical_sources_resolved(g["axes"], g["vertices"]):
            continue
        dims = trial["dimension"] + len(trial["clocks"])
        values = 2. * (.65 * trial["charge_by_module"] + .35 * trial["joint_by_module"])
        penalty = dims * np.log(len(model.active))
        fits.append((values.sum() - penalty, values, penalty, trial))
    options = [r for r in fits if r[3]["count"] == incumbent]
    if not options:
        return prediction, dict(report, reason="no qualified comparison at incumbent count")
    old = max(options, key=lambda r: r[0])
    new = max(fits, key=lambda r: r[0])
    trial = new[3]
    gain = new[0] - old[0]
    if incumbent == trial["count"] or gain <= 6.6349:
        return prediction, dict(report, best_count=trial["count"], score_gain=float(gain))
    difference = new[1] - old[1]
    votes = module_samples(len(difference)) @ difference - (new[2] - old[2])
    fraction = float(np.mean(votes > 0))
    report.update(best_count=trial["count"], family=trial["label"], score_gain=float(gain),
                  module_fraction=fraction)
    if fraction < .84:
        return prediction, report
    shares = trial["fractions"]["prompt"]
    if not supported_shares(prediction, shares, particle):
        return prediction, dict(report, protected_primary=True)
    if trial["count"] < incumbent and not preserves_distributed_light(*lost_ring_signal(prediction, shares)):
        return prediction, dict(report, protected_old_core=True)
    return dict(prediction, fractions=shares), dict(report, applied=True, previous_count=incumbent)
