"""Rank analytic light hypotheses and resolve adjacent ring counts."""

import numpy as np

REVIEW_FIELDS = (
    "continuous_cone",
    "elastic_terminal_pion",
    "matched_photon_branch",
    "terminal_after_grouped_track",
    "charged_chain_with_bounded_light",
    "mixed_hadron_history",
    "specular_beam_window",
    "proton_sections",
    "short_return_evidence",
    "intervening_hadron",
    "aperture_residual_evidence",
    "late_recoil",
    "downstream_bend",
    "mixed_mass_contours",
    "detached_charged_pair",
    "linked_mass_transition",
    "early_aperture_daughter",
    "detached_pion_replacement",
    "same_mass_recoil",
)


def choose(trials, event):
    """Rank the candidate counts and return the selected PMT charge shares."""
    log_hits = np.log(max(len(event.pmt_ids), 2))
    reports = []
    for trial in trials:
        charge = np.asarray(trial["charge_by_module"])
        joint = np.asarray(trial["joint_by_module"])
        dimension = trial["dimension"] + len(trial["clocks"])
        credit = trial.get("visible_charge_credit", 0.0)
        score = (
            2.0 * (charge + 0.35 * (joint - charge)).sum()
            - dimension * log_hits
            - trial.get("scattering_cost", 0.0)
            + credit
            + trial.get("resolved_ring_credit", 0.0)
        )
        report = dict(
            family=trial["label"],
            count=trial["count"],
            score=float(score),
            support=[r["gate_pmt_support"] for r in trial["neighborhoods"]],
        )
        if credit > 0.0:
            report.update(
                visible_charge_credit=credit,
                visible_charge_evidence=trial["visible_charge_evidence"],
            )
        if "resolved_ring_credit" in trial:
            report.update(
                resolved_ring_credit=trial["resolved_ring_credit"],
                resolved_ring_evidence=trial["resolved_ring_evidence"],
            )
        for name in REVIEW_FIELDS:
            if name in trial:
                report[name] = trial[name]
        reports.append(report)
    index = max(range(len(trials)), key=lambda j: reports[j]["score"])
    nominal = index
    winner = reports[index]
    if winner["count"] == 2 and winner["family"] == "matched_counted_light":
        # A source transfer can divide all of an existing ring's fitted
        # charge without explaining any additional observed illumination.
        # Compare the same reported partitions before accepting that split.
        rivals = [
            j
            for j, report in enumerate(reports)
            if report["count"] == 1 and winner["score"] - report["score"] <= log_hits
        ]
        if rivals:
            from expected_dice import partition
            from photon_partition import photon_numbers

            charge = event.charges_pe
            photons = photon_numbers(charge)
            weights = np.minimum(charge, 2.0)
            tubes = event.pmt_ids
            pooled = partition(
                trials[index]["fractions"]["prompt"], photons, weights, tubes
            )[:, 0]
            for j in sorted(rivals, key=lambda k: -reports[k]["score"]):
                competitor = partition(
                    trials[j]["fractions"]["prompt"], photons, weights, tubes
                )
                if np.array_equal(pooled, competitor[:, 0]):
                    index = j
                    break
    from charge_time_merge import preferred

    index, merged = preferred(trials, reports, index, event)
    if merged is not None:
        reports[index] = dict(reports[index], split_review=merged)
    elif index == nominal:
        from calibrated_receiver_review import preferred as receiver_preferred

        index, transfer = receiver_preferred(trials, reports, index, event)
        if transfer is not None:
            reports[index] = dict(reports[index], receiver_transfer=transfer)
    from observable_electron_turns import consolidate_reported_turns

    row = consolidate_reported_turns(trials[index])
    if row is not trials[index]:
        trials[index] = row
        reports[index] = dict(
            reports[index],
            family=row["label"],
            count=row["count"],
            support=[r["gate_pmt_support"] for r in row["neighborhoods"]],
        )
    return trials[index]["fractions"]["prompt"], reports[index], reports
