"""Compare fitted optical cones with the diffuse-only hypothesis on the same active PMTs."""

import numpy as np
from scipy.special import softmax

from wcte.counting import optical_sources_resolved, track_counting
from wctering.seeding.optical_seed_fit import active_geometry
from wctering.seeding.partition_support import _final_partition_background_assignment


def eligible(fit, count, ids, inverse, charge):
    from readout import observation

    if not optical_sources_resolved(fit["axes"], fit["vertices"]):
        return False
    if not np.isfinite(fit["ll"]) or not np.isfinite(fit["posterior"]).all():
        return False
    if set(fit["labels"]) - {0} != set(range(1, count + 1)):
        return False
    obs = observation(charge)
    for fraction in fit["posterior"][1:]:
        missing = np.ones(len(ids))
        np.multiply.at(missing, inverse, obs.no_source(charge, np.clip(fraction, 0., 1.)))
        if (1. - missing).sum() < track_counting.get().min_track_pmts:
            return False
    return True


def classify(payload, inputs, bank, summaries):
    """Use a penalized charge likelihood and the dispersion of gains across mPMTs."""
    ids, _, charge, _ = inputs
    active, _, _ = active_geometry()
    hit = np.searchsorted(active, ids)
    tubes, inverse = np.unique(ids, return_inverse=True)
    q = np.minimum(charge, 2.)
    observed = np.bincount(hit, weights=q, minlength=len(active))
    _, modules = np.unique(active // 100, return_inverse=True)
    module_count = int(modules.max()) + 1
    eligible_bank = {}
    # The amplitude-only null uses the same diffuse template as the one-cone fit.
    null = bank[1]["shapes"][0] if 1 in bank else np.full(len(active), 1. / len(active))
    by_module = {0: np.zeros(module_count)}
    detail = {0: dict(parameters=0, twice_log_likelihood_gain=0., score=0.)}
    n = max(len(tubes), 2)
    for k in sorted(bank):
        candidates = [bank[k], *summaries[k]["_candidates"]]
        for fit in sorted(candidates, key=lambda r: r["ll"], reverse=True):
            if not eligible(fit, k, tubes, inverse, charge):
                continue
            density = fit["weights"] @ fit["shapes"]
            # Summed over all PMTs the intensity term cancels, but retaining it
            # per module counts both unexplained pulses and light predicted on empty tubes.
            terms = 2. * (observed * np.log(np.maximum(density, 1e-300) / null)
                          - q.sum() * (density - null))
            by_module[k] = np.bincount(modules, weights=terms, minlength=module_count)
            eligible_bank[k] = fit
            break
    scores = np.full(4, -np.inf)
    scores[0] = 0.
    previous = 0
    for k in eligible_bank:
        gain = by_module[k] - by_module[previous]
        se = float(np.std(gain, ddof=1) * np.sqrt(module_count)) if module_count > 1 else 0.
        # Three data-derived vertex coordinates, two axis angles, opening,
        # width and intensity per additional cone. Neighboring PMTs on one
        # module see correlated light, so charge concentrated on a single
        # module provides less convincing evidence for a new cone.
        penalty = 8 * (k - previous) * np.log(n)
        scores[k] = scores[previous] + gain.sum() - penalty - se
        detail[k] = dict(parameters=8*k, twice_log_likelihood_gain=float(by_module[k].sum()),
                         compared_to=previous, complexity_penalty=float(penalty),
                         module_standard_error=se, score=float(scores[k]))
        previous = k
    selected = int(np.argmax(scores))
    weights = softmax(scores / 2.)
    bank.update(eligible_bank)
    result = dict(payload, predicted_ring_class=selected)
    result["final_partition_background_assignment"] = _final_partition_background_assignment(result, selected)
    result["unified_counter"] = dict(
        model_id="optical_module_evidence", class_order=[0, 1, 2, 3],
        available_classes=np.isfinite(scores).tolist(), class_scores=weights.tolist(),
        score_semantics="Normalized penalized optical evidence weights; no probability calibration.",
        evidence=detail,
    )
    return result, summaries.get(selected, {}).get("_candidates")
