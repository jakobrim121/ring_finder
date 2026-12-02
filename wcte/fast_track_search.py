"""Fit competing emission histories on one set of measured optical geometries."""

from contextlib import ExitStack
from time import process_time

import numpy as np
from scipy.optimize import minimize_scalar

from .counting import optical_sources_resolved, track_counting
from .track_reviews import ReviewContext
from .track_selection import choose


def diffuse(choice):
    """Profile the total yield of the gate-uniform, zero-ring hypothesis."""
    from predictive_score import log_probabilities
    from light_competition import Template

    m = choice.model
    times = np.empty((len(m.active), 0))

    def scores(x):
        intensity = np.exp(x) * m.bg
        return choice.selection.score(intensity[:, None], times)[0]

    peak = np.log(max(1.0, m.total))
    x = minimize_scalar(
        lambda a: -scores(a).sum(),
        bounds=(peak - 4.0, peak + 4.0),
        method="bounded",
        options={"xatol": 0.001},
    ).x
    q = log_probabilities(m.obs, np.exp(x) * m.bg, m.ix)[0]
    strength = float(np.exp(x))
    field = (strength * m.bg)[:, None]
    template = Template(
        "diffuse",
        m.bg[None, :],
        times,
        np.array([strength]),
        (),
        np.zeros(0, dtype=int),
        1,
        {},
        np.array([0]),
    )
    return dict(
        label="diffuse",
        amplitude=strength,
        count=0,
        dimension=1,
        clocks=[],
        neighborhoods=[],
        _template=template,
        _rates=field,
        charge_by_module=np.bincount(choice.modules, weights=q),
        joint_by_module=np.bincount(choice.modules, weights=scores(x)),
        fractions={"prompt": np.ones((len(m.ix), 1))},
    )


def hypotheses(event, bank, particle, raw=None):
    """Build the diffuse, optical and charged-trajectory trial bank."""
    from aperture_multiplicity_review import histories
    from coupled_model import Model
    from light_competition import Competition, optical_template, short_lepton_templates
    from threshold_light import bounded_shapes, soft_replacements, fit_replacement
    from material_cone import paths_for_ridge, physical_variants
    from wctering.likelihood.geometry import common_background
    from wctering.seeding.beam_count import beam_cones, pair_cones

    model = Model(
        event.pmt_ids,
        event.charges_pe,
        common_background(bank[1]["vertices"][0]),
        ("muon",),
        4,
        2,
    )
    choice = Competition(
        event, model, prompt=True, module_charge=True, primary_models={}
    )
    choice.retain_transport = True
    choice.fast_prompt = True
    choice.time_weight = 0.35
    choice.minimum = track_counting.get().min_track_pmts
    trials = [diffuse(choice)]
    reviews = ReviewContext(choice, particle)
    optics = reviews.optics
    charged_by_shape = {}
    early_fit = None

    from optical_calorimeter import sensitivity

    def register_sources(count, geometry, template):
        for ring in range(1, count + 1):
            field = template.shapes[ring].tobytes()
            reviews.optical_origins[field] = geometry, ring - 1
            reviews.calibration[field] = sensitivity(model, geometry, ring - 1)
            reviews.soft_by_shape[field] = bounded_shapes(
                model, geometry, template, ring
            )
            charged_by_shape[field] = paths_for_ridge(model, geometry, template, ring)

    def single_margin(records):
        from simultaneous_turns import point

        score = [(point(t, event), t["count"]) for t in reviews.qualify(records)]
        one = max((s for s, k in score if k == 1), default=-np.inf)
        rival = max((s for s, k in score if k != 1), default=-np.inf)
        return one - rival

    def add(trial, transport=None):
        if trial is not None and all(
            r["gate_pmt_support"] >= track_counting.get().min_track_pmts
            for r in trial["neighborhoods"]
        ):
            if transport is not None:
                trial["_transport"] = transport
            elif trial.get("particles") and trial.get("parameters") is not None:
                trial["_transport"] = (trial["particles"], trial["parameters"])
            trials.append(trial)

    def test_template(template, transport=None):
        add(choice.fit(template, iterations=24), transport)
        for material in physical_variants(choice, template, charged_by_shape):
            add(material, transport)
        for group in template.core_groups:
            if len(group) != 1:
                continue
            column = group[0]
            options = reviews.soft_by_shape.get(template.shapes[column].tobytes(), ())
            if not options:
                continue
            controls = []
            for rival, keep in soft_replacements(template, column, options):
                ll = model.obs.score(rival.amplitudes @ rival.shapes, model.ix)[0]
                controls.append((ll, rival, keep))
            if controls:
                _, rival, keep = max(controls, key=lambda item: item[0])
                add(fit_replacement(choice, rival, keep), transport)

    for n, geometry in bank.items():
        if not optical_sources_resolved(geometry["axes"], geometry["vertices"]):
            continue
        template = optical_template(model, geometry, f"optical_{n}")
        if template is None:
            continue
        optics[n] = geometry, template
        register_sources(n, geometry, template)
        test_template(template)
        if n > 1:
            for ring in range(1, n + 1):
                for alternative in short_lepton_templates(
                    model, geometry, template, ring, flex_core=False
                ):
                    add(choice.fit(alternative, iterations=18))

    if particle in ("pion", "proton") and optics:
        from short_kink import matched
        from elastic_changes import compare as compare_elastic
        from conversion_light import compare as compare_conversions
        from finite_daughter import compare as compare_daughters
        from value_seed_beam_candidate import fit as surveyed_primary

        beam, state, _, record = surveyed_primary(
            event, model.bg, particle, budget=56, delta_scale=0.0, beam_survey=True
        )
        if beam is None:
            beam, state, _, record = choice.finite_primary(particle, delta_scale=0.0)
        entry = (beam, state, None, record)
        reviews.beam_anchor = entry
        if beam is not None and record["count"] == 1:
            primary = matched(choice, beam, state, ((0,),), "short_primary")
            if primary is not None:
                primary.update(
                    parameters=state["parameters"],
                    particles=(particle,),
                    order=record["order"],
                )
                add(primary)
            for template in beam_cones(choice, beam, state, optics):
                test_template(template, ((particle,), state["parameters"]))
        ranked = [(0.0, g, t) for g, t in optics.values()]
        endpoints, kinks, _ = histories(choice, particle, ranked, starts_per_family=1)
        reviews.early_mechanical = endpoints + kinks
        for trial in endpoints + kinks:
            add(trial)
        pair = max(
            (r for r in endpoints if r["count"] == 2 and r.get("lineage_sections")),
            key=lambda r: r["charge"] + 0.35 * (r["joint"] - r["charge"]),
            default=None,
        )
        if pair is not None:
            for template in pair_cones(choice, pair, optics):
                test_template(template, (pair["particles"], pair["parameters"]))
        from local_interaction import interactions

        for trial in interactions(choice, particle, (beam, state, None, record), pair):
            add(trial)
        for trial in compare_elastic(choice, particle, entry, trials):
            add(trial)
        from interior_reaction import compare as interior_reactions

        trials.extend(interior_reactions(choice, entry, particle, optics))
        # A well separated single-track solution still competes with localized
        # conversion light and with a physical short hadron before ending the search.
        compared_conversions = False
        if single_margin(trials) > 2.0 * np.log(1000.0):
            stage = trials + compare_conversions(choice, trials, optics)
            stage.extend(compare_daughters(choice, stage, reviews.optical_origins))
            if single_margin(stage) > 2.0 * np.log(1000.0):
                from late_hadron_recovery import eligible
                from simultaneous_turns import point

                earlier = reviews.finish(stage, choose)
                chosen = choose(list(earlier), event)[1]
                if chosen["count"] != 1:
                    return earlier
                incumbent = max(
                    (
                        row
                        for row in earlier
                        if row["count"] == 1 and row["label"] == chosen["family"]
                    ),
                    key=lambda row: point(row, event),
                    default=None,
                )
                if incumbent is None or not eligible(choice, incumbent, particle):
                    return earlier
                early_fit = earlier, incumbent
            trials = stage
            compared_conversions = True
        from scattering_modes import alternatives

        trials.extend(alternatives(choice, trials))
        if not compared_conversions:
            trials.extend(compare_conversions(choice, trials, optics))
        from simultaneous_turns import compare as joint_turns

        trials.extend(joint_turns(choice, trials, optics))
        from branch_emission import compare as outgoing_branches

        trials.extend(outgoing_branches(choice, trials, optics))
    from movable_optical_ridges import refine as refit_ridges

    for n, geometry in refit_ridges(choice, bank):
        if not optical_sources_resolved(geometry["axes"], geometry["vertices"]):
            continue
        template = optical_template(model, geometry, "joint_ridges_" + str(n))
        if template is None:
            continue
        register_sources(n, geometry, template)
        test_template(template)
    from finite_daughter import compare as compare_daughters

    trials.extend(compare_daughters(choice, trials, reviews.optical_origins))
    if particle in ("pion", "proton"):
        from residual_charged_track import compare as independent_segments

        trials.extend(independent_segments(choice, trials, optics))
        from causal_track_geometry import compare as timed_geometry

        trials.extend(timed_geometry(choice, trials))
    final = reviews.finish(trials, choose)
    if early_fit is None:
        return final
    from late_hadron_recovery import compare as check_recoil

    earlier, incumbent = early_fit
    return earlier + check_recoil(choice, incumbent, final)


def reconstruct_tracks(raw, event_id, particle):
    from arc_render_cache import cached_arcs
    from charge_starts import fixed_recoil
    from geometry_cache import reuse_geometry
    from physical_pulse import clock_values
    from expected_dice import partition
    from photon_partition import photon_numbers
    from track_coordinates import adaptive_quadrature
    from transport_panels import cached_panels
    from wctering.receiver.cache import event_cache
    from wctering.seeding.search import seeded_event

    start = process_time()
    with ExitStack() as scope:
        for manager in (
            event_cache(96),
            cached_arcs(True),
            fixed_recoil(True),
            reuse_geometry(True),
            clock_values(True),
            cached_panels(True),
            adaptive_quadrature(),
        ):
            scope.enter_context(manager)
        event, _, bank, _ = seeded_event(
            dict(raw, count_method="optical_bank"), event_id
        )
        seed_cpu = process_time() - start
        ids = event.pmt_ids
        if 1 not in bank or len(np.unique(ids)) < track_counting.get().min_unique_pmts:
            shares = np.ones((len(ids), 1))
            selected = dict(family="insufficient_observable_light", count=0)
            reports = []
        elif len(np.unique(ids)) < len(ids) or not event.timing_selection.get(
            "prompt_window_ns"
        ):
            from wctering.seeding.analytic_count import eligible

            unique, inverse = np.unique(ids, return_inverse=True)
            valid = [
                (g["ll"] - 4 * n * np.log(max(len(ids), 2)), n, g)
                for n, g in bank.items()
                if eligible(g, n, unique, inverse, event.charges_pe)
            ]
            if valid:
                _, n, geometry = max(valid, key=lambda row: row[0])
                shares = geometry["posterior"].T.copy()
            else:
                n, shares = 0, np.ones((len(ids), 1))
            selected = dict(family="charge_only", count=n)
            reports = []
        else:
            trials = hypotheses(event, bank, particle, raw)
            shares, selected, reports = choose(trials, event)
        if shares.shape[1] > 1:
            shares = partition(
                shares,
                photon_numbers(event.charges_pe),
                np.minimum(event.charges_pe, 2.0),
                ids,
            )
    return (
        dict(
            input_indices=event.input_indices,
            pmt_ids=ids,
            charges=event.charges_pe,
            fractions=shares,
        ),
        dict(selected=selected, candidates=reports, truth_used=False),
        dict(
            track_evidence=dict(
                initializations=1,
                optical_cpu=seed_cpu,
                total_cpu=process_time() - start,
            )
        ),
    )
