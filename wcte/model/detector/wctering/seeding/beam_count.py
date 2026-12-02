"""Compare cone and surveyed finite-beam hypotheses on the same detector readout."""

from functools import lru_cache

import numpy as np


def beam_cones(choice, beam, state, optics):
    from chain_sources import paths
    from light_competition import Template
    from physical_pulse import components
    from source import trajectory
    from wcte.counting import optical_sources_resolved

    rates, centers = components(choice.event, beam, state, separate_knockon=True, all_receivers=True)
    amplitudes = rates.sum(axis=0)
    shapes = rates.T / np.maximum(amplitudes, 1.e-300)[:, None]
    track = paths(state["parameters"][:-2])[0][0]
    endpoint, tangent, *_ = trajectory(track, np.ones(1))

    for count, (geometry, optical) in optics.items():
        # Replace the cone with the largest overlap with the beam's direct light.
        # Also test an omitted incoming track when the resulting count is at most three.
        overlap = np.sqrt(shapes[1]) @ np.sqrt(optical.shapes[1:].T)
        closest = np.argmax(overlap)
        subsets = [tuple(j for j in range(count) if j != closest)]
        if count <= 2:
            subsets.append(tuple(range(count)))
        for subset in subsets:
            if not subset:
                continue
            retained = np.asarray(subset)
            vertices = np.vstack((endpoint[0], geometry["vertices"][retained]))
            axes = np.vstack((tangent[0], geometry["axes"][retained]))
            if not optical_sources_resolved(axes, vertices):
                continue
            extra = len(subset)
            base = len(amplitudes)
            groups = ((1,), *((base + i,) for i in range(extra)))
            yield Template(
                "beam_cones",
                np.vstack((shapes, optical.shapes[1 + retained])),
                np.column_stack((centers, optical.center[:, retained])),
                np.r_[amplitudes, optical.amplitudes[1 + retained]],
                groups,
                np.r_[np.zeros(base - 1, dtype=int), np.arange(1, 1 + extra)],
                beam.dimension + 8 * extra,
                {},
                intensity_groups=np.r_[0, np.ones(base - 1, dtype=int), np.arange(2, 2 + extra)],
            )


def pair_cones(choice, pair, optics):
    """Add the least-overlapping free cone to an energy-conserving charged pair."""
    from chain_sources import paths
    from finite_chains import factory
    from light_competition import Template
    from physical_pulse import components
    from source import trajectory
    from wcte.counting import optical_sources_resolved

    model = factory(choice.event, choice.model.bg, pair["particles"], 2 * pair["order"])
    state = model(pair["parameters"], True)
    rate, centers = components(choice.event, model, state, separate_knockon=True, all_receivers=True)
    amplitudes = rate.sum(axis=0)
    shapes = rate.T / np.maximum(amplitudes[:, None], 1e-300)
    groups = tuple(tuple(1 + 2 * j for j in s) for s in pair["lineage_sections"])
    core_density = np.stack([rate[:, list(g)].sum(axis=1) for g in groups])
    core_density /= np.maximum(core_density.sum(axis=1, keepdims=True), 1e-300)
    sections = [p for p, _ in paths(pair["parameters"][:-2])]
    ends = [trajectory(sections[s[-1]], np.ones(1)) for s in pair["lineage_sections"]]
    vertices = [t[0][0] for t in ends]
    tangents = [t[1][0] for t in ends]
    n = len(shapes)
    for k, (geometry, optical) in optics.items():
        if k < 2:
            continue
        overlap = np.sqrt(core_density) @ np.sqrt(optical.shapes[1:].T)
        j = int(np.argmin(overlap.max(axis=0)))
        if not optical_sources_resolved([*tangents, geometry["axes"][j]],
                                        [*vertices, geometry["vertices"][j]]):
            continue
        yield Template(
            "charged_pair_plus_cone", np.vstack((shapes, optical.shapes[1+j])),
            np.column_stack((centers, optical.center[:, j])), np.r_[amplitudes, optical.amplitudes[1+j]],
            (*groups, (n,)), np.r_[np.zeros(n-1, dtype=int), 1], model.dimension+8, {},
            intensity_groups=np.r_[0, np.ones(n-1, dtype=int), 2],
        )


@lru_cache(maxsize=4)
def module_samples(n):
    """Deterministic bootstrap of whole detector modules for fit stability."""
    return np.random.default_rng(20261127).multinomial(n, np.full(n, 1. / n), size=256)


def compare(event, particle, bank, diagnostic, *, connected=False):
    from coupled_model import Model
    from light_competition import Competition, optical_template
    from short_kink import matched
    from value_seed_beam_candidate import fit
    from wcte.counting import track_counting
    from wctering.likelihood.geometry import common_background
    from wctering.seeding.partition_support import _final_partition_background_assignment

    counter = diagnostic["unified_counter"]
    if diagnostic["predicted_ring_class"] == 0 or 1 not in bank:
        return diagnostic
    # The selected-first-pulse likelihood expects one readout per tube.
    if len(event.pmt_ids) != len(np.unique(event.pmt_ids)):
        counter["timed_comparison"] = "repeated PMT readouts"
        return diagnostic
    if not event.timing_selection.get("prompt_window_ns"):
        return diagnostic
    background = common_background(np.asarray(bank[1]["vertices"][0]))
    receiver = Model(event.pmt_ids, event.charges_pe, background, ("muon",), 4, 2)
    choice = Competition(event, receiver, prompt=True, module_charge=True)
    minimum = track_counting.get().min_track_pmts
    trials = []

    def add(result):
        if result is not None and min((r["gate_pmt_support"] for r in result["neighborhoods"]), default=0.) >= minimum:
            trials.append(result)

    optical = {}
    for k, geometry in bank.items():
        if counter["available_classes"][k]:
            template = optical_template(receiver, geometry, f"optical_{k}")
            if template is not None:
                optical[k] = geometry, template
                add(choice.fit(template))
    beam, state, _, detail = fit(event, background, particle, budget=56, delta_scale=0.)
    if beam is not None and detail["count"] == 1:
        add(matched(choice, beam, state, ((0,),), "finite_beam"))
        for template in beam_cones(choice, beam, state, optical):
            add(choice.fit(template, iterations=28))
    if connected:
        # Compare continuous charged histories with separate observable rings.
        # A turning or slowing parent and a subthreshold secondary must have
        # competing explanations before a pronounced shoulder is counted.
        from aperture_multiplicity_review import histories
        from light_competition import short_lepton_templates

        scored_optics = [(0., geometry, template) for geometry, template in optical.values()]
        if scored_optics:
            endpoints, turns, _ = histories(choice, particle, scored_optics)
            for trial in endpoints + turns:
                add(trial)
            for k, (geometry, template) in optical.items():
                if k < 2:
                    continue
                for ring in range(1, k + 1):
                    for alternative in short_lepton_templates(receiver, geometry, template, ring, flex_core=True):
                        add(choice.fit(alternative))
            pairs = [r for r in endpoints if r["count"] == 2 and r.get("lineage_sections")]
            if pairs:
                pair = max(pairs, key=lambda t: .65 * t["charge"] + .35 * t["joint"])
                for extra in pair_cones(choice, pair, optical):
                    add(choice.fit(extra))
    if not trials:
        return diagnostic
    # Reuse the charge/time weighting of the released physical primary comparison.
    # Each cone has a free emission clock; the core and its knock-on light share one.
    scores = np.stack([2. * (.65 * t["charge_by_module"] + .35 * t["joint_by_module"]) for t in trials])
    dimensions = np.array([t["dimension"] + len(t["clocks"]) for t in trials])
    penalties = dimensions * np.log(len(receiver.active))
    central = scores.sum(axis=1) - penalties
    best = int(np.argmax(central))
    winning = trials[best]
    counts = np.array([t["count"] for t in trials])
    # Subtract the same module reference to reduce cancellation in resampled scores.
    alternative = module_samples(scores.shape[1]) @ (scores - scores[best]).T - penalties
    frequency = np.bincount(counts[np.argmax(alternative, axis=1)], minlength=4) / len(alternative)
    details = [
        dict(family=t["label"], count=t["count"], delta_score=float(central[i] - central[best]),
             support=[r["gate_pmt_support"] for r in t["neighborhoods"]])
        for i, t in enumerate(trials)
    ]
    count = int(np.searchsorted(np.cumsum(frequency), .5)) if connected else int(counts[best])
    best_of_count = max(np.flatnonzero(counts == count), key=central.__getitem__)
    winning = trials[best_of_count]
    if count not in bank:
        return diagnostic
    diagnostic = dict(diagnostic, predicted_ring_class=count)
    diagnostic["final_partition_background_assignment"] = _final_partition_background_assignment(diagnostic, count)
    diagnostic["unified_counter"] = dict(counter, model_id="beam_cone_module_evidence",
        class_scores=frequency.tolist(), selected_family=winning["label"], timed_models=details,
        score_semantics="Fraction of detector-module bootstrap samples selecting each fitted count.")
    return diagnostic
